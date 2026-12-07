/* Seedable replacement for std::random_device, for local reproducible matches (macOS only).
 *
 * The cg engine draws every shuffle and coin flip from std::random_device, which cannot be
 * seeded. Loaded with DYLD_INSERT_LIBRARIES, this library interposes random_device::operator()
 * with splitmix64 streams:
 *   stream 0  the game itself (battle_start / battle_select)
 *   stream 1  everything else (agents' search_begin / search_step worlds)
 * so two agents playing the same seed see the same game randomness even if their searches
 * consume different amounts. Until seedrng_seed() is called a stream falls back to arc4random.
 * Built by ptcg/seeding.py; never shipped in a submission.
 */
#include <stdint.h>
#include <stdlib.h>

#define N_STREAMS 2
static uint64_t state[N_STREAMS];
static int seeded[N_STREAMS];
static uint64_t calls[N_STREAMS];
static int cur = 1;

static uint32_t next(int s) {
    calls[s]++;
    if (!seeded[s]) return arc4random();
    uint64_t z = (state[s] += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return (uint32_t)((z ^ (z >> 31)) >> 32);
}

void seedrng_seed(int s, uint64_t seed) { state[s] = seed; seeded[s] = 1; calls[s] = 0; }
void seedrng_unseed(int s) { seeded[s] = 0; }
int seedrng_use(int s) { int old = cur; cur = s; return old; }
uint64_t seedrng_calls(int s) { return calls[s]; }
int seedrng_active(void) { return 1; }

/* unsigned std::__1::random_device::operator()() -- `this` arrives in x0 and is unused. */
extern unsigned _ZNSt3__113random_deviceclEv(void *self);
static unsigned my_rd_call(void *self) { (void)self; return next(cur); }

__attribute__((used)) static struct { const void *replacement, *replacee; } interposers[]
    __attribute__((section("__DATA,__interpose"))) = {
    {(const void *)my_rd_call, (const void *)_ZNSt3__113random_deviceclEv},
};
