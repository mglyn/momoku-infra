// SPDX-License-Identifier: GPL-3.0-only
// High-throughput multi-threaded static Mix9sVQ Value (+ optional Policy) evaluator for offline relabeling.
// Protocol (little-endian binary on stdin/stdout):
//   Repeated chunks:
//     stdin  <- uint32 N (N == 0 or EOF terminates)
//     stdin  <- N * 58 bytes: packed (own[29], opp[29]) big-endian bit-order planes (225 cells)
//     stdout -> default:            N * 12 bytes:  float32[3]   = [W, L, D] softmax probabilities
//     stdout -> --with-policy:      N * 912 bytes: float32[228] = [W, L, D] + 225-cell row-major Policy softmax
//                                   (0.0f on occupied cells; cell 112=(7,7)=1.0f on empty board, matching Momoku UCI)
//     stdout -> --with-policy-lse:  N * 916 bytes: float32[229] = [W, L, D] + 225-cell Policy softmax + [lse]
//                                   where lse = log(sum_{empty} exp(raw_logit)) (0.0f on empty board ply 0)
//
// Build against Momoku@b7e8cc5:
//   g++ -O3 -DNDEBUG -std=c++20 -msse4.1 -mavx2 -mfma -ffp-contract=off -pthread \
//       -DNOMINMAX -DUSE_AVX2 -DUSE_SSE \
//       -I<momoku>/src -I<momoku>/third_party/lz4/include \
//       datagen/nnue_batch_eval.cpp \
//       <momoku>/src/nnue/{network,nnue_accumulator,weights,weight_stream}.cpp \
//       <momoku>/src/nnue/backends/backend_avx2.cpp \
//       <momoku>/build/cmake/linux-nnue-avx2/third_party/lz4/liblz4.a \
//       -o nnue_batch_eval

#include "nnue/network.h"
#include "nnue/nnue_accumulator.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kBoardSize = 15;
constexpr int kCells = kBoardSize * kBoardSize;
constexpr int kPackedBytes = 29;
constexpr int kRowBytes = 2 * kPackedBytes;

bool readExact(void* dst, size_t nbytes) {
	auto* p = static_cast<uint8_t*>(dst);
	size_t got = 0;
	while (got < nbytes) {
		size_t r = std::fread(p + got, 1, nbytes - got, stdin);
		if (r == 0)
			return false;
		got += r;
	}
	return true;
}

bool writeExact(const void* src, size_t nbytes) {
	const auto* p = static_cast<const uint8_t*>(src);
	size_t put = 0;
	while (put < nbytes) {
		size_t w = std::fwrite(p + put, 1, nbytes - put, stdout);
		if (w == 0)
			return false;
		put += w;
	}
	return std::fflush(stdout) == 0;
}

void evalRange(const Momoku::NNUE::Weight& weight,
			   const uint8_t* inBuf,
			   float* outBuf,
			   size_t begin,
			   size_t end,
			   bool withPolicy,
			   bool withPolicyLse) {
	Momoku::NNUE::Accumulator acc(weight);
	const size_t outStride = withPolicyLse ? static_cast<size_t>(3 + kCells + 1)
										   : (withPolicy ? static_cast<size_t>(3 + kCells) : 3u);
	int emptyCells[kCells];
	float policyLogits[kCells];

	for (size_t i = begin; i < end; ++i) {
		const uint8_t* own = inBuf + i * kRowBytes;
		const uint8_t* opp = own + kPackedBytes;
		int movesApplied = 0;
		int emptyCount = 0;
		for (int c = 0; c < kCells; ++c) {
			const int byteIdx = c >> 3;
			const uint8_t mask = static_cast<uint8_t>(0x80u >> (c & 7));
			const bool hasOwn = (own[byteIdx] & mask) != 0;
			const bool hasOpp = (opp[byteIdx] & mask) != 0;
			if (hasOwn) {
				acc.move(weight, 0, c % kBoardSize, c / kBoardSize);
				++movesApplied;
			} else if (hasOpp) {
				acc.move(weight, 1, c % kBoardSize, c / kBoardSize);
				++movesApplied;
			} else if (withPolicy) {
				emptyCells[emptyCount++] = c;
			}
		}
		float* rowOut = outBuf + i * outStride;
		auto [win, loss, draw] = acc.evaluateValue(weight);
		const float peak = std::max({win, loss, draw});
		win = std::exp(win - peak);
		loss = std::exp(loss - peak);
		draw = std::exp(draw - peak);
		const float inv = 1.0f / (win + loss + draw);
		rowOut[0] = win * inv;
		rowOut[1] = loss * inv;
		rowOut[2] = draw * inv;

		if (withPolicy) {
			float* polOut = rowOut + 3;
			std::memset(polOut, 0, static_cast<size_t>(kCells) * sizeof(float));
			float lseVal = 0.0f;
			if (movesApplied == 0) {
				polOut[(kBoardSize / 2) * kBoardSize + (kBoardSize / 2)] = 1.0f;
			} else if (emptyCount > 0) {
				acc.evaluatePolicy(weight, emptyCells, emptyCount, policyLogits);
				float maxLogit = policyLogits[0];
				for (int k = 1; k < emptyCount; ++k)
					maxLogit = std::max(maxLogit, policyLogits[k]);
				double sum = 0.0;
				double probs[kCells];
				for (int k = 0; k < emptyCount; ++k) {
					probs[k] = std::exp(static_cast<double>(policyLogits[k] - maxLogit));
					sum += probs[k];
				}
				if (sum > 0.0) {
					lseVal = static_cast<float>(static_cast<double>(maxLogit) + std::log(sum));
					const double invSum = 1.0 / sum;
					for (int k = 0; k < emptyCount; ++k)
						polOut[emptyCells[k]] = static_cast<float>(probs[k] * invSum);
				} else {
					const float u = 1.0f / static_cast<float>(emptyCount);
					for (int k = 0; k < emptyCount; ++k)
						polOut[emptyCells[k]] = u;
				}
			}
			if (withPolicyLse)
				rowOut[3 + kCells] = lseVal;
		}

		while (movesApplied > 0) {
			acc.undo();
			--movesApplied;
		}
	}
}

} // namespace

int main(int argc, char** argv) {
	try {
		std::string weightPath;
		int numThreads = 8;
		bool withPolicy = false;
		bool withPolicyLse = false;
		for (int i = 1; i < argc; ++i) {
			std::string arg = argv[i];
			if (arg == "--weight" && i + 1 < argc) {
				weightPath = argv[++i];
			} else if (arg == "--threads" && i + 1 < argc) {
				numThreads = std::max(1, std::atoi(argv[++i]));
			} else if (arg == "--with-policy") {
				withPolicy = true;
			} else if (arg == "--with-policy-lse") {
				withPolicy = true;
				withPolicyLse = true;
			} else {
				std::cerr << "Usage: nnue_batch_eval --weight <file.bin.lz4> [--threads N] [--with-policy] [--with-policy-lse]\n";
				return 2;
			}
		}
		if (weightPath.empty()) {
			std::cerr << "ERROR: --weight is required\n";
			return 2;
		}

		// Freestyle ruleMaskBit == 1u
		auto loaded = Momoku::NNUE::loadNetwork(weightPath.c_str(), 1u, false);
		const Momoku::NNUE::Weight& weight = *loaded.weight;
		const size_t outStride = withPolicyLse ? static_cast<size_t>(3 + kCells + 1)
											   : (withPolicy ? static_cast<size_t>(3 + kCells) : 3u);

		std::vector<uint8_t> inBuf;
		std::vector<float> outBuf;

		while (true) {
			uint32_t n = 0;
			if (!readExact(&n, sizeof(n)) || n == 0)
				break;
			if (n > 2000000u) {
				std::cerr << "ERROR: chunk size too large: " << n << "\n";
				return 1;
			}
			inBuf.resize(static_cast<size_t>(n) * kRowBytes);
			outBuf.resize(static_cast<size_t>(n) * outStride);
			if (!readExact(inBuf.data(), inBuf.size())) {
				std::cerr << "ERROR: unexpected EOF reading board payload\n";
				return 1;
			}
			const int effThreads = std::min<int>(numThreads, static_cast<int>(n));
			if (effThreads <= 1) {
				evalRange(weight, inBuf.data(), outBuf.data(), 0, n, withPolicy, withPolicyLse);
			} else {
				std::vector<std::thread> workers;
				workers.reserve(effThreads);
				for (int t = 0; t < effThreads; ++t) {
					const size_t b = (static_cast<size_t>(n) * t) / effThreads;
					const size_t e = (static_cast<size_t>(n) * (t + 1)) / effThreads;
					workers.emplace_back(evalRange, std::cref(weight), inBuf.data(), outBuf.data(), b, e, withPolicy, withPolicyLse);
				}
				for (auto& th : workers)
					th.join();
			}
			if (!writeExact(outBuf.data(), outBuf.size() * sizeof(float))) {
				std::cerr << "ERROR: failed writing output payload\n";
				return 1;
			}
		}
		return 0;
	} catch (const std::exception& e) {
		std::cerr << "ERROR: " << e.what() << "\n";
		return 1;
	}
}
