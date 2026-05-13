#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr int kRankCount = 5;
constexpr int kBitsPerCard = 3;
constexpr int kCardsPerLane = 21;
constexpr int kMaxPackedCards = kCardsPerLane * 2;
constexpr int kMaxModuleCards = 16;
constexpr unsigned long long kEmptyKey = 0xffffffffffffffffULL;

enum Rank : std::uint8_t {
    kSpot = 0,
    kJack = 1,
    kQueen = 2,
    kKing = 3,
    kAce = 4,
};

struct Hash128 {
    unsigned long long lo = 0;
    unsigned long long hi = 0;
};

struct PackedDeck {
    unsigned long long lanes[2] = {0, 0};
    std::uint8_t length = 0;
};

struct SearchState {
    PackedDeck decks[2];
    std::uint8_t totalCards[2] = {0, 0};
    std::uint8_t knownCounts[kRankCount] = {0, 0, 0, 0, 0};
    std::uint8_t nextLeader = 0;
    std::uint8_t depth = 0;
    std::int16_t score = 0;
};

struct RelativeModule {
    std::uint8_t length = 0;
    std::uint8_t owners[kMaxModuleCards] = {0};
    std::uint8_t ranks[kMaxModuleCards] = {0};
    std::uint8_t winnerRelative = 0;
    std::uint8_t playedCounts[2] = {0, 0};
    std::uint8_t rankCounts[kRankCount] = {0, 0, 0, 0, 0};
    Hash128 hash{};
};

struct KernelResult {
    SearchState state{};
    Hash128 hash{};
    std::uint8_t valid = 0;
    std::uint8_t loopHit = 0;
};

struct TempPlay {
    std::uint8_t owner = 0;
    std::uint8_t rank = 0;
};

struct Options {
    int maxExpansions = 256;
    int maxModuleDepth = 3;
    int maxModuleCards = 12;
    int childLimit = 10;
    int hashSlots = 1 << 15;
    int eigenIterations = 12;
    bool printModules = false;
    bool runEigenDemo = true;
};

struct DeviceContext {
    RelativeModule* modules = nullptr;
    SearchState* states = nullptr;
    KernelResult* results = nullptr;
    unsigned long long* visitedLo = nullptr;
    unsigned long long* visitedHi = nullptr;
    int moduleCount = 0;
    int hashSlots = 0;
};

constexpr std::array<std::uint8_t, kRankCount> kCardLimits{36, 4, 4, 4, 4};

__device__ __constant__ std::uint8_t dCardLimits[kRankCount];

#define CUDA_CHECK(call)                                                                                              \
    do {                                                                                                              \
        cudaError_t error__ = (call);                                                                                 \
        if (error__ != cudaSuccess) {                                                                                 \
            std::cerr << "CUDA error at " << __FILE__ << ':' << __LINE__ << ": " << cudaGetErrorString(error__)    \
                      << std::endl;                                                                                   \
            std::exit(1);                                                                                             \
        }                                                                                                             \
    } while (false)

__host__ __device__ constexpr int iabs(const int value) {
    return value < 0 ? -value : value;
}

__host__ __device__ constexpr bool is_face(const std::uint8_t rank) {
    return rank != kSpot;
}

__host__ __device__ constexpr int cover_cards(const std::uint8_t rank) {
    return static_cast<int>(rank);
}

__host__ __device__ unsigned long long mix64(unsigned long long value) {
    value ^= value >> 30U;
    value *= 0xbf58476d1ce4e5b9ULL;
    value ^= value >> 27U;
    value *= 0x94d049bb133111ebULL;
    value ^= value >> 31U;
    return value;
}

__host__ __device__ void hash_mix(Hash128& hash, const unsigned long long value) {
    hash.lo = mix64(hash.lo ^ (value + 0x9e3779b97f4a7c15ULL));
    hash.hi = mix64(hash.hi + (value ^ 0xc2b2ae3d27d4eb4fULL));
}

__host__ __device__ std::uint8_t deck_get(const PackedDeck& deck, const int index) {
    const int lane = index / kCardsPerLane;
    const int shift = (index % kCardsPerLane) * kBitsPerCard;
    return static_cast<std::uint8_t>((deck.lanes[lane] >> shift) & 0x7ULL);
}

__host__ __device__ void deck_set(PackedDeck& deck, const int index, const std::uint8_t rank) {
    const int lane = index / kCardsPerLane;
    const int shift = (index % kCardsPerLane) * kBitsPerCard;
    const unsigned long long mask = 0x7ULL << shift;
    deck.lanes[lane] = (deck.lanes[lane] & ~mask) | (static_cast<unsigned long long>(rank) << shift);
}

__host__ __device__ bool deck_prepend(PackedDeck& deck, const std::uint8_t* cards, const int count) {
    if (count < 0 || deck.length + count > kMaxPackedCards) {
        return false;
    }
    for (int index = static_cast<int>(deck.length) - 1; index >= 0; --index) {
        deck_set(deck, index + count, deck_get(deck, index));
    }
    for (int index = 0; index < count; ++index) {
        deck_set(deck, index, cards[index]);
    }
    deck.length = static_cast<std::uint8_t>(deck.length + count);
    return true;
}

__host__ __device__ void deck_drop_front(PackedDeck& deck, const int count) {
    if (count <= 0) {
        return;
    }
    const int oldLength = deck.length;
    const int newLength = oldLength - count;
    for (int index = 0; index < newLength; ++index) {
        deck_set(deck, index, deck_get(deck, index + count));
    }
    for (int index = newLength; index < oldLength; ++index) {
        deck_set(deck, index, kSpot);
    }
    deck.length = static_cast<std::uint8_t>(newLength);
}

__host__ __device__ bool deck_equal(const PackedDeck& lhs, const PackedDeck& rhs) {
    return lhs.length == rhs.length && lhs.lanes[0] == rhs.lanes[0] && lhs.lanes[1] == rhs.lanes[1];
}

__host__ __device__ int deck_compare(const PackedDeck& lhs, const PackedDeck& rhs) {
    if (lhs.length != rhs.length) {
        return lhs.length < rhs.length ? -1 : 1;
    }
    if (lhs.lanes[0] != rhs.lanes[0]) {
        return lhs.lanes[0] < rhs.lanes[0] ? -1 : 1;
    }
    if (lhs.lanes[1] != rhs.lanes[1]) {
        return lhs.lanes[1] < rhs.lanes[1] ? -1 : 1;
    }
    return 0;
}

__host__ __device__ std::int16_t compute_score(const SearchState& state) {
    return static_cast<std::int16_t>(static_cast<int>(state.depth) - iabs(static_cast<int>(state.totalCards[0]) -
                                                                           static_cast<int>(state.totalCards[1])));
}

__host__ __device__ int core_compare(const SearchState& lhs, const SearchState& rhs) {
    if (lhs.totalCards[0] != rhs.totalCards[0]) {
        return lhs.totalCards[0] < rhs.totalCards[0] ? -1 : 1;
    }
    if (lhs.totalCards[1] != rhs.totalCards[1]) {
        return lhs.totalCards[1] < rhs.totalCards[1] ? -1 : 1;
    }
    if (lhs.nextLeader != rhs.nextLeader) {
        return lhs.nextLeader < rhs.nextLeader ? -1 : 1;
    }
    if (const int leftCmp = deck_compare(lhs.decks[0], rhs.decks[0]); leftCmp != 0) {
        return leftCmp;
    }
    if (const int rightCmp = deck_compare(lhs.decks[1], rhs.decks[1]); rightCmp != 0) {
        return rightCmp;
    }
    for (int rank = 0; rank < kRankCount; ++rank) {
        if (lhs.knownCounts[rank] != rhs.knownCounts[rank]) {
            return lhs.knownCounts[rank] < rhs.knownCounts[rank] ? -1 : 1;
        }
    }
    return 0;
}

__host__ __device__ SearchState swap_players(const SearchState& state) {
    SearchState swapped = state;
    swapped.decks[0] = state.decks[1];
    swapped.decks[1] = state.decks[0];
    swapped.totalCards[0] = state.totalCards[1];
    swapped.totalCards[1] = state.totalCards[0];
    swapped.nextLeader = static_cast<std::uint8_t>(state.nextLeader ^ 1U);
    swapped.score = compute_score(swapped);
    return swapped;
}

__host__ __device__ SearchState canonical_state(const SearchState& state) {
    const SearchState swapped = swap_players(state);
    return core_compare(swapped, state) < 0 ? swapped : state;
}

__host__ __device__ Hash128 hash_state_core(const SearchState& state) {
    const SearchState canonical = canonical_state(state);
    Hash128 hash{0x123456789abcdef0ULL, 0x0fedcba987654321ULL};
    hash_mix(hash, canonical.decks[0].lanes[0]);
    hash_mix(hash, canonical.decks[0].lanes[1]);
    hash_mix(hash, canonical.decks[1].lanes[0]);
    hash_mix(hash, canonical.decks[1].lanes[1]);
    hash_mix(hash, canonical.decks[0].length);
    hash_mix(hash, canonical.decks[1].length << 8U);
    hash_mix(hash, canonical.totalCards[0] | (static_cast<unsigned long long>(canonical.totalCards[1]) << 8U) |
                         (static_cast<unsigned long long>(canonical.nextLeader) << 16U));
    unsigned long long counts = 0;
    for (int rank = 0; rank < kRankCount; ++rank) {
        counts |= static_cast<unsigned long long>(canonical.knownCounts[rank]) << (rank * 8U);
    }
    hash_mix(hash, counts);
    return hash;
}

__host__ __device__ bool states_equal_core(const SearchState& lhs, const SearchState& rhs) {
    if (lhs.totalCards[0] != rhs.totalCards[0] || lhs.totalCards[1] != rhs.totalCards[1] ||
        lhs.nextLeader != rhs.nextLeader) {
        return false;
    }
    if (!deck_equal(lhs.decks[0], rhs.decks[0]) || !deck_equal(lhs.decks[1], rhs.decks[1])) {
        return false;
    }
    for (int rank = 0; rank < kRankCount; ++rank) {
        if (lhs.knownCounts[rank] != rhs.knownCounts[rank]) {
            return false;
        }
    }
    return true;
}

__host__ __device__ bool forward_module(const SearchState& predecessor, const RelativeModule& module,
                                        SearchState* successor) {
    const std::uint8_t leader = predecessor.nextLeader;
    std::uint8_t played[2] = {0, 0};
    for (int index = 0; index < module.length; ++index) {
        const std::uint8_t owner = static_cast<std::uint8_t>(leader ^ module.owners[index]);
        if (played[owner] >= predecessor.decks[owner].length) {
            return false;
        }
        if (deck_get(predecessor.decks[owner], played[owner]) != module.ranks[index]) {
            return false;
        }
        ++played[owner];
    }

    *successor = predecessor;
    deck_drop_front(successor->decks[0], played[0]);
    deck_drop_front(successor->decks[1], played[1]);

    const std::uint8_t winner = static_cast<std::uint8_t>(leader ^ module.winnerRelative);
    const std::uint8_t loser = static_cast<std::uint8_t>(winner ^ 1U);
    if (successor->totalCards[loser] < played[loser]) {
        return false;
    }
    successor->totalCards[winner] = static_cast<std::uint8_t>(predecessor.totalCards[winner] + played[loser]);
    successor->totalCards[loser] = static_cast<std::uint8_t>(predecessor.totalCards[loser] - played[loser]);
    for (int rank = 0; rank < kRankCount; ++rank) {
        if (successor->knownCounts[rank] < module.rankCounts[rank]) {
            return false;
        }
        successor->knownCounts[rank] = static_cast<std::uint8_t>(successor->knownCounts[rank] - module.rankCounts[rank]);
    }
    successor->nextLeader = winner;
    successor->depth = predecessor.depth > 0 ? static_cast<std::uint8_t>(predecessor.depth - 1U) : 0;
    successor->score = compute_score(*successor);
    return true;
}

__host__ __device__ bool build_predecessor(const SearchState& successor, const RelativeModule& module,
                                           const std::uint8_t* cardLimits, SearchState* predecessor) {
    const std::uint8_t leader = static_cast<std::uint8_t>(successor.nextLeader ^ module.winnerRelative);
    const std::uint8_t winner = successor.nextLeader;

    std::uint8_t prepend[2][kMaxModuleCards] = {{0}, {0}};
    std::uint8_t prependCount[2] = {0, 0};
    for (int index = 0; index < module.length; ++index) {
        const std::uint8_t owner = static_cast<std::uint8_t>(leader ^ module.owners[index]);
        prepend[owner][prependCount[owner]++] = module.ranks[index];
    }

    const std::uint8_t loser = static_cast<std::uint8_t>(winner ^ 1U);
    const int winnerTotal = static_cast<int>(successor.totalCards[winner]) - static_cast<int>(prependCount[loser]);
    const int loserTotal = static_cast<int>(successor.totalCards[loser]) + static_cast<int>(prependCount[loser]);
    if (winnerTotal < 0 || loserTotal < 0 || winnerTotal > 52 || loserTotal > 52) {
        return false;
    }

    *predecessor = successor;
    predecessor->totalCards[winner] = static_cast<std::uint8_t>(winnerTotal);
    predecessor->totalCards[loser] = static_cast<std::uint8_t>(loserTotal);
    predecessor->nextLeader = leader;
    predecessor->depth = static_cast<std::uint8_t>(successor.depth + 1U);
    for (int rank = 0; rank < kRankCount; ++rank) {
        const int updated = static_cast<int>(successor.knownCounts[rank]) + static_cast<int>(module.rankCounts[rank]);
        if (updated > cardLimits[rank]) {
            return false;
        }
        predecessor->knownCounts[rank] = static_cast<std::uint8_t>(updated);
    }
    if (!deck_prepend(predecessor->decks[0], prepend[0], prependCount[0]) ||
        !deck_prepend(predecessor->decks[1], prepend[1], prependCount[1])) {
        return false;
    }
    if (predecessor->decks[0].length > predecessor->totalCards[0] || predecessor->decks[1].length > predecessor->totalCards[1]) {
        return false;
    }
    predecessor->score = compute_score(*predecessor);

    SearchState replay{};
    return forward_module(*predecessor, module, &replay) && states_equal_core(replay, successor);
}

__device__ bool seen_or_insert_hash(const Hash128 hash, unsigned long long* visitedLo, unsigned long long* visitedHi,
                                    const int hashSlots) {
    int slot = static_cast<int>(hash.lo % static_cast<unsigned long long>(hashSlots));
    for (int probe = 0; probe < 32; ++probe) {
        const unsigned long long found = atomicCAS(&visitedLo[slot], kEmptyKey, hash.lo);
        if (found == kEmptyKey) {
            visitedHi[slot] = hash.hi;
            return false;
        }
        if (found == hash.lo && visitedHi[slot] == hash.hi) {
            return true;
        }
        slot = (slot + 1) % hashSlots;
    }
    return false;
}

__global__ void expand_predecessors_kernel(const SearchState* states, const int stateCount, const RelativeModule* modules,
                                           const int moduleCount, unsigned long long* visitedLo,
                                           unsigned long long* visitedHi, const int hashSlots,
                                           KernelResult* outResults) {
    __shared__ std::uint8_t sharedLimits[kRankCount];
    if (threadIdx.x < kRankCount) {
        sharedLimits[threadIdx.x] = dCardLimits[threadIdx.x];
    }
    __syncthreads();

    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int totalWork = stateCount * moduleCount;
    if (index >= totalWork) {
        return;
    }

    outResults[index].valid = 0;
    outResults[index].loopHit = 0;

    const SearchState& successor = states[index / moduleCount];
    const RelativeModule& module = modules[index % moduleCount];
    bool countsValid = true;
    for (int rank = 0; rank < kRankCount; ++rank) {
        countsValid &= static_cast<int>(successor.knownCounts[rank]) + static_cast<int>(module.rankCounts[rank]) <=
                       static_cast<int>(sharedLimits[rank]);
    }

    const unsigned int rejectedMask = __ballot_sync(0xffffffffU, !countsValid);
    if (rejectedMask == 0xffffffffU) {
        return;
    }
    if (!countsValid) {
        return;
    }

    SearchState predecessor{};
    if (!build_predecessor(successor, module, sharedLimits, &predecessor)) {
        return;
    }

    const Hash128 hash = hash_state_core(predecessor);
    outResults[index].state = predecessor;
    outResults[index].hash = hash;
    outResults[index].loopHit = seen_or_insert_hash(hash, visitedLo, visitedHi, hashSlots) ? 1 : 0;
    outResults[index].valid = 1;
}

__global__ void matvec_kernel(const float* matrix, const float* input, float* output, const int dimension) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= dimension) {
        return;
    }
    float sum = 0.0f;
    const float* matrixRow = matrix + static_cast<std::size_t>(row) * dimension;
    for (int col = 0; col < dimension; ++col) {
        sum += matrixRow[col] * input[col];
    }
    output[row] = sum;
}

char rank_symbol(const std::uint8_t rank) {
    switch (rank) {
    case kSpot:
        return 'S';
    case kJack:
        return 'J';
    case kQueen:
        return 'Q';
    case kKing:
        return 'K';
    case kAce:
        return 'A';
    default:
        return '?';
    }
}

std::string deck_to_string(const PackedDeck& deck) {
    std::string output;
    output.reserve(deck.length);
    for (int index = 0; index < deck.length; ++index) {
        output.push_back(rank_symbol(deck_get(deck, index)));
    }
    return output;
}

std::string counts_to_string(const std::uint8_t* counts) {
    std::ostringstream stream;
    stream << "S:" << static_cast<int>(counts[kSpot]) << " J:" << static_cast<int>(counts[kJack])
           << " Q:" << static_cast<int>(counts[kQueen]) << " K:" << static_cast<int>(counts[kKing])
           << " A:" << static_cast<int>(counts[kAce]);
    return stream.str();
}

std::string module_to_string(const RelativeModule& module) {
    std::ostringstream stream;
    stream << '[';
    for (int index = 0; index < module.length; ++index) {
        if (index > 0) {
            stream << ' ';
        }
        stream << (module.owners[index] == 0 ? 'L' : 'R') << ':' << rank_symbol(module.ranks[index]);
    }
    stream << "] winner=" << (module.winnerRelative == 0 ? 'L' : 'R') << " played="
           << static_cast<int>(module.playedCounts[0]) << '/' << static_cast<int>(module.playedCounts[1]);
    return stream.str();
}

std::string state_to_string(const SearchState& state) {
    std::ostringstream stream;
    stream << "totals=" << static_cast<int>(state.totalCards[0]) << '/' << static_cast<int>(state.totalCards[1])
           << " next=P" << static_cast<int>(state.nextLeader + 1) << " depth=" << static_cast<int>(state.depth)
           << " score=" << state.score << " known{" << counts_to_string(state.knownCounts) << "} P1["
           << deck_to_string(state.decks[0]) << "] P2[" << deck_to_string(state.decks[1]) << ']';
    return stream.str();
}

Hash128 hash_relative_module(const std::vector<TempPlay>& plays, const std::uint8_t winner) {
    Hash128 hash{0x6a09e667f3bcc909ULL, 0xbb67ae8584caa73bULL};
    hash_mix(hash, static_cast<unsigned long long>(plays.size()) | (static_cast<unsigned long long>(winner) << 8U));
    for (const TempPlay& play : plays) {
        hash_mix(hash, static_cast<unsigned long long>(play.owner) | (static_cast<unsigned long long>(play.rank) << 8U));
    }
    return hash;
}

bool validate_relative_module(const RelativeModule& module) {
    if (module.length < 2 || module.owners[0] != 0 || !is_face(module.ranks[0])) {
        return false;
    }

    std::uint8_t attacker = 0;
    int cursor = 1;
    int cover = cover_cards(module.ranks[0]);
    while (true) {
        const std::uint8_t responder = static_cast<std::uint8_t>(attacker ^ 1U);
        bool answered = false;
        for (int attempt = 0; attempt < cover; ++attempt) {
            if (cursor >= module.length) {
                return false;
            }
            if (module.owners[cursor] != responder) {
                return false;
            }
            if (is_face(module.ranks[cursor])) {
                attacker = responder;
                cover = cover_cards(module.ranks[cursor]);
                ++cursor;
                answered = true;
                break;
            }
            ++cursor;
        }
        if (!answered) {
            return cursor == module.length && module.winnerRelative == attacker;
        }
    }
}

bool module_exists(const std::vector<RelativeModule>& modules, const RelativeModule& candidate) {
    for (const RelativeModule& existing : modules) {
        if (existing.length != candidate.length || existing.winnerRelative != candidate.winnerRelative) {
            continue;
        }
        bool same = true;
        for (int index = 0; index < candidate.length; ++index) {
            if (existing.owners[index] != candidate.owners[index] || existing.ranks[index] != candidate.ranks[index]) {
                same = false;
                break;
            }
        }
        if (same) {
            return true;
        }
    }
    return false;
}

void finalize_module(const std::vector<TempPlay>& plays, const std::uint8_t winner,
                     std::vector<RelativeModule>& modules) {
    if (plays.empty() || plays.size() > static_cast<std::size_t>(kMaxModuleCards)) {
        return;
    }
    RelativeModule candidate{};
    candidate.length = static_cast<std::uint8_t>(plays.size());
    candidate.winnerRelative = winner;
    for (std::size_t index = 0; index < plays.size(); ++index) {
        candidate.owners[index] = plays[index].owner;
        candidate.ranks[index] = plays[index].rank;
        ++candidate.playedCounts[plays[index].owner];
        ++candidate.rankCounts[plays[index].rank];
    }
    candidate.hash = hash_relative_module(plays, winner);
    if (!validate_relative_module(candidate) || module_exists(modules, candidate)) {
        return;
    }
    modules.push_back(candidate);
}

void enumerate_responses(std::vector<TempPlay>& plays, const std::uint8_t attacker, const std::uint8_t faceRank,
                         const int depth, const int maxDepth, const int maxCards,
                         std::vector<RelativeModule>& modules) {
    const std::uint8_t responder = static_cast<std::uint8_t>(attacker ^ 1U);
    const int cover = cover_cards(faceRank);

    if (static_cast<int>(plays.size()) + cover <= maxCards) {
        for (int attempt = 0; attempt < cover; ++attempt) {
            plays.push_back({responder, kSpot});
        }
        finalize_module(plays, attacker, modules);
        plays.resize(plays.size() - cover);
    }

    if (depth >= maxDepth) {
        return;
    }

    for (int faceIndex = 0; faceIndex < cover; ++faceIndex) {
        const int required = static_cast<int>(plays.size()) + faceIndex + 1;
        if (required > maxCards) {
            break;
        }
        for (int attempt = 0; attempt < faceIndex; ++attempt) {
            plays.push_back({responder, kSpot});
        }
        for (std::uint8_t counterFace = kJack; counterFace <= kAce; ++counterFace) {
            plays.push_back({responder, counterFace});
            enumerate_responses(plays, responder, counterFace, depth + 1, maxDepth, maxCards, modules);
            plays.pop_back();
        }
        plays.resize(plays.size() - faceIndex);
    }
}

std::vector<RelativeModule> generate_modules(const int maxDepth, const int maxCards) {
    std::vector<RelativeModule> modules;
    for (std::uint8_t starter = kJack; starter <= kAce; ++starter) {
        std::vector<TempPlay> plays;
        plays.push_back({0, starter});
        enumerate_responses(plays, 0, starter, 0, maxDepth, maxCards, modules);
    }
    std::sort(modules.begin(), modules.end(), [](const RelativeModule& lhs, const RelativeModule& rhs) {
        if (lhs.length != rhs.length) {
            return lhs.length < rhs.length;
        }
        if (lhs.playedCounts[1] != rhs.playedCounts[1]) {
            return lhs.playedCounts[1] > rhs.playedCounts[1];
        }
        return lhs.hash.lo < rhs.hash.lo;
    });
    return modules;
}

SearchState build_terminal_sink() {
    SearchState sink{};
    sink.totalCards[0] = 52;
    sink.totalCards[1] = 0;
    sink.nextLeader = 0;
    sink.depth = 0;
    sink.score = compute_score(sink);
    return sink;
}

bool is_goal_state(const SearchState& state) {
    if (state.totalCards[0] != 26 || state.totalCards[1] != 26) {
        return false;
    }
    if (state.decks[0].length != 26 || state.decks[1].length != 26) {
        return false;
    }
    for (int rank = 0; rank < kRankCount; ++rank) {
        if (state.knownCounts[rank] != kCardLimits[rank]) {
            return false;
        }
    }
    return true;
}

bool better_state(const SearchState& lhs, const SearchState& rhs) {
    if (lhs.score != rhs.score) {
        return lhs.score > rhs.score;
    }
    const int lhsKnown = lhs.decks[0].length + lhs.decks[1].length;
    const int rhsKnown = rhs.decks[0].length + rhs.decks[1].length;
    if (lhsKnown != rhsKnown) {
        return lhsKnown > rhsKnown;
    }
    return core_compare(lhs, rhs) < 0;
}

DeviceContext make_device_context(const std::vector<RelativeModule>& modules, const int hashSlots) {
    DeviceContext context{};
    context.moduleCount = static_cast<int>(modules.size());
    context.hashSlots = hashSlots;

    CUDA_CHECK(cudaMemcpyToSymbol(dCardLimits, kCardLimits.data(), kCardLimits.size() * sizeof(std::uint8_t)));
    CUDA_CHECK(cudaMalloc(&context.modules, modules.size() * sizeof(RelativeModule)));
    CUDA_CHECK(cudaMemcpy(context.modules, modules.data(), modules.size() * sizeof(RelativeModule), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&context.states, sizeof(SearchState)));
    CUDA_CHECK(cudaMalloc(&context.results, modules.size() * sizeof(KernelResult)));
    CUDA_CHECK(cudaMalloc(&context.visitedLo, hashSlots * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&context.visitedHi, hashSlots * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(context.visitedLo, 0xff, hashSlots * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(context.visitedHi, 0xff, hashSlots * sizeof(unsigned long long)));
    return context;
}

void release_device_context(DeviceContext& context) {
    cudaFree(context.modules);
    cudaFree(context.states);
    cudaFree(context.results);
    cudaFree(context.visitedLo);
    cudaFree(context.visitedHi);
    context = {};
}

std::vector<KernelResult> get_predecessors(const DeviceContext& context, const SearchState& state) {
    CUDA_CHECK(cudaMemcpy(context.states, &state, sizeof(SearchState), cudaMemcpyHostToDevice));
    const int threads = 128;
    const int blocks = (context.moduleCount + threads - 1) / threads;
    expand_predecessors_kernel<<<blocks, threads>>>(context.states, 1, context.modules, context.moduleCount,
                                                    context.visitedLo, context.visitedHi, context.hashSlots,
                                                    context.results);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<KernelResult> results(context.moduleCount);
    CUDA_CHECK(cudaMemcpy(results.data(), context.results, results.size() * sizeof(KernelResult), cudaMemcpyDeviceToHost));
    return results;
}

float coupling_weight(const RelativeModule& lhs, const RelativeModule& rhs) {
    const int lhsSwing = static_cast<int>(lhs.playedCounts[1]) - static_cast<int>(lhs.playedCounts[0]);
    const int rhsSwing = static_cast<int>(rhs.playedCounts[1]) - static_cast<int>(rhs.playedCounts[0]);
    int pressure = 0;
    for (int rank = 0; rank < kRankCount; ++rank) {
        const int combined = static_cast<int>(lhs.rankCounts[rank]) + static_cast<int>(rhs.rankCounts[rank]);
        const int softLimit = std::max(1, static_cast<int>(kCardLimits[rank]) / 2);
        pressure += std::max(0, combined - softLimit);
    }
    const float balanceTerm = 1.0f / (1.0f + static_cast<float>(iabs(lhsSwing + rhsSwing)));
    const float pressureTerm = 1.0f / (1.0f + static_cast<float>(pressure));
    const float handoffTerm = lhs.winnerRelative == rhs.winnerRelative ? 1.1f : 0.95f;
    return balanceTerm * pressureTerm * handoffTerm;
}

std::vector<float> run_eigen_demo(const std::vector<RelativeModule>& modules, const int iterations) {
    const int dimension = static_cast<int>(modules.size());
    std::vector<float> matrix(static_cast<std::size_t>(dimension) * dimension, 0.0f);
    for (int row = 0; row < dimension; ++row) {
        float rowSum = 0.0f;
        for (int col = 0; col < dimension; ++col) {
            const float weight = coupling_weight(modules[row], modules[col]);
            matrix[static_cast<std::size_t>(row) * dimension + col] = weight;
            rowSum += weight;
        }
        if (rowSum > 0.0f) {
            for (int col = 0; col < dimension; ++col) {
                matrix[static_cast<std::size_t>(row) * dimension + col] /= rowSum;
            }
        }
    }

    float* deviceMatrix = nullptr;
    float* deviceInput = nullptr;
    float* deviceOutput = nullptr;
    CUDA_CHECK(cudaMalloc(&deviceMatrix, matrix.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&deviceInput, dimension * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&deviceOutput, dimension * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(deviceMatrix, matrix.data(), matrix.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<float> vector(dimension, 1.0f / static_cast<float>(dimension));
    std::vector<float> scratch(dimension, 0.0f);
    CUDA_CHECK(cudaMemcpy(deviceInput, vector.data(), vector.size() * sizeof(float), cudaMemcpyHostToDevice));

    const int threads = 128;
    const int blocks = (dimension + threads - 1) / threads;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        matvec_kernel<<<blocks, threads>>>(deviceMatrix, deviceInput, deviceOutput, dimension);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(scratch.data(), deviceOutput, scratch.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float norm = 0.0f;
        for (const float value : scratch) {
            norm += value;
        }
        if (norm == 0.0f) {
            break;
        }
        for (float& value : scratch) {
            value /= norm;
        }
        CUDA_CHECK(cudaMemcpy(deviceInput, scratch.data(), scratch.size() * sizeof(float), cudaMemcpyHostToDevice));
        vector = scratch;
    }

    cudaFree(deviceMatrix);
    cudaFree(deviceInput);
    cudaFree(deviceOutput);
    return vector;
}

bool parse_int_arg(const char* text, int* outValue) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0') {
        return false;
    }
    *outValue = static_cast<int>(value);
    return true;
}

Options parse_options(const int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string_view arg = argv[index];
        auto require_value = [&](int* outValue) {
            if (index + 1 >= argc || !parse_int_arg(argv[index + 1], outValue)) {
                std::cerr << "Invalid value for " << arg << std::endl;
                std::exit(1);
            }
            ++index;
        };
        if (arg == "--max-expansions") {
            require_value(&options.maxExpansions);
        } else if (arg == "--max-module-depth") {
            require_value(&options.maxModuleDepth);
        } else if (arg == "--max-module-cards") {
            require_value(&options.maxModuleCards);
        } else if (arg == "--child-limit") {
            require_value(&options.childLimit);
        } else if (arg == "--hash-slots") {
            require_value(&options.hashSlots);
        } else if (arg == "--eigen-iters") {
            require_value(&options.eigenIterations);
        } else if (arg == "--print-modules") {
            options.printModules = true;
        } else if (arg == "--no-eigen") {
            options.runEigenDemo = false;
        } else {
            std::cerr << "Unknown argument: " << arg << std::endl;
            std::exit(1);
        }
    }
    return options;
}

void print_module_table(const std::vector<RelativeModule>& modules) {
    for (std::size_t index = 0; index < modules.size(); ++index) {
        std::cout << std::setw(3) << index << "  " << module_to_string(modules[index]) << std::endl;
    }
}

} // namespace

int main(int argc, char** argv) {
    const Options options = parse_options(argc, argv);
    const std::vector<RelativeModule> modules = generate_modules(options.maxModuleDepth, options.maxModuleCards);
    if (modules.empty()) {
        std::cerr << "No trick modules generated; raise --max-module-cards or --max-module-depth." << std::endl;
        return 1;
    }

    if (options.printModules) {
        print_module_table(modules);
    }

    DeviceContext device = make_device_context(modules, options.hashSlots);
    std::vector<SearchState> stack;
    stack.push_back(build_terminal_sink());

    SearchState best = stack.back();
    bool foundGoal = false;
    SearchState goal{};
    int potentialLoops = 0;

    for (int expansion = 0; expansion < options.maxExpansions && !stack.empty(); ++expansion) {
        SearchState current = stack.back();
        stack.pop_back();
        if (better_state(current, best)) {
            best = current;
        }
        if (is_goal_state(current)) {
            foundGoal = true;
            goal = current;
            break;
        }

        std::vector<KernelResult> rawChildren = get_predecessors(device, current);
        std::vector<SearchState> children;
        children.reserve(rawChildren.size());
        for (const KernelResult& result : rawChildren) {
            if (!result.valid) {
                continue;
            }
            potentialLoops += result.loopHit != 0;
            children.push_back(result.state);
        }
        std::sort(children.begin(), children.end(), [](const SearchState& lhs, const SearchState& rhs) {
            return better_state(lhs, rhs);
        });
        if (static_cast<int>(children.size()) > options.childLimit) {
            children.resize(options.childLimit);
        }
        for (auto it = children.rbegin(); it != children.rend(); ++it) {
            stack.push_back(*it);
        }
    }

    std::cout << "Generated modules: " << modules.size() << std::endl;
    std::cout << "Potential loop hits: " << potentialLoops << std::endl;
    if (foundGoal) {
        std::cout << "Goal state reached." << std::endl;
        std::cout << state_to_string(goal) << std::endl;
    } else {
        std::cout << "Best state reached:" << std::endl;
        std::cout << state_to_string(best) << std::endl;
    }

    if (options.runEigenDemo) {
        const std::vector<float> eigenVector = run_eigen_demo(modules, options.eigenIterations);
        std::vector<int> ordering(modules.size());
        for (std::size_t index = 0; index < ordering.size(); ++index) {
            ordering[index] = static_cast<int>(index);
        }
        std::sort(ordering.begin(), ordering.end(), [&](const int lhs, const int rhs) {
            return eigenVector[lhs] > eigenVector[rhs];
        });

        std::cout << "Top steady-state module weights:" << std::endl;
        const int limit = std::min<int>(5, ordering.size());
        for (int rank = 0; rank < limit; ++rank) {
            const int moduleIndex = ordering[rank];
            std::cout << std::fixed << std::setprecision(4) << eigenVector[moduleIndex] << "  "
                      << module_to_string(modules[moduleIndex]) << std::endl;
        }
    }

    release_device_context(device);
    return 0;
}