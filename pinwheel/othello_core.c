/* 64-bit bitboard Othello (Reversi) engine: rules, heuristic + alpha-beta + exact endgame solver.
 *
 * Bit layout: sq = r * 8 + c, where r in 0..7 (rows '1'..'8') and c in 0..7 (cols 'a'..'h').
 * Always operates from the perspective of the side to move (`me` vs `opp`).
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NOT_A_FILE 0xFEFEFEFEFEFEFEFEULL
#define NOT_H_FILE 0x7F7F7F7F7F7F7F7FULL

#define INF_SCORE   10000000
#define WIN_BASE     1000000
#define TT_BITS     16
#define TT_SIZE     (1 << TT_BITS)
#define TT_MASK     (TT_SIZE - 1)

#define TT_EXACT 0
#define TT_LOWER 1
#define TT_UPPER 2

typedef struct {
    uint64_t key;
    int32_t score;
    uint32_t gen;
    int8_t depth;
    uint8_t flag;
    int8_t best_sq;
    uint8_t mode; /* 0 = heuristic, 1 = exact */
} TTEntry;

typedef struct {
    TTEntry tt[TT_SIZE];
    uint64_t nodes;
    uint32_t gen;
} Engine;

static uint64_t Z_ME[64];
static uint64_t Z_OPP[64];
static int Z_INIT = 0;

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void init_zobrist(void) {
    if (Z_INIT) return;
    uint64_t seed = 0x2026120207E110ULL;
    for (int i = 0; i < 64; i++) {
        Z_ME[i] = splitmix64(&seed);
        Z_OPP[i] = splitmix64(&seed);
    }
    Z_INIT = 1;
}

static inline uint64_t hash_pos(uint64_t me, uint64_t opp) {
    uint64_t h = 0;
    uint64_t x = me;
    while (x) {
        int sq = __builtin_ctzll(x);
        h ^= Z_ME[sq];
        x &= x - 1;
    }
    x = opp;
    while (x) {
        int sq = __builtin_ctzll(x);
        h ^= Z_OPP[sq];
        x &= x - 1;
    }
    return h;
}

/* Tie-break order: lexicographically smallest coordinate ('a1' < 'a2' < ... < 'h8'). */
static inline int lex_rank(int sq) {
    return (sq & 7) * 8 + (sq >> 3);
}

uint64_t othello_legal_moves(uint64_t me, uint64_t opp) {
    uint64_t empty = ~(me | opp);
    uint64_t moves = 0;
    uint64_t m, t;

    /* East (+1) */
    m = opp & NOT_A_FILE;
    t = m & ((me & NOT_H_FILE) << 1);
    t |= m & (t << 1); t |= m & (t << 1); t |= m & (t << 1); t |= m & (t << 1); t |= m & (t << 1);
    moves |= empty & ((t & NOT_H_FILE) << 1);

    /* West (-1) */
    m = opp & NOT_H_FILE;
    t = m & ((me & NOT_A_FILE) >> 1);
    t |= m & (t >> 1); t |= m & (t >> 1); t |= m & (t >> 1); t |= m & (t >> 1); t |= m & (t >> 1);
    moves |= empty & ((t & NOT_A_FILE) >> 1);

    /* South (+8) */
    t = opp & (me << 8);
    t |= opp & (t << 8); t |= opp & (t << 8); t |= opp & (t << 8); t |= opp & (t << 8); t |= opp & (t << 8);
    moves |= empty & (t << 8);

    /* North (-8) */
    t = opp & (me >> 8);
    t |= opp & (t >> 8); t |= opp & (t >> 8); t |= opp & (t >> 8); t |= opp & (t >> 8); t |= opp & (t >> 8);
    moves |= empty & (t >> 8);

    /* SE (+9) */
    m = opp & NOT_A_FILE;
    t = m & ((me & NOT_H_FILE) << 9);
    t |= m & (t << 9); t |= m & (t << 9); t |= m & (t << 9); t |= m & (t << 9); t |= m & (t << 9);
    moves |= empty & ((t & NOT_H_FILE) << 9);

    /* SW (+7) */
    m = opp & NOT_H_FILE;
    t = m & ((me & NOT_A_FILE) << 7);
    t |= m & (t << 7); t |= m & (t << 7); t |= m & (t << 7); t |= m & (t << 7); t |= m & (t << 7);
    moves |= empty & ((t & NOT_A_FILE) << 7);

    /* NE (-7) */
    m = opp & NOT_A_FILE;
    t = m & ((me & NOT_H_FILE) >> 7);
    t |= m & (t >> 7); t |= m & (t >> 7); t |= m & (t >> 7); t |= m & (t >> 7); t |= m & (t >> 7);
    moves |= empty & ((t & NOT_H_FILE) >> 7);

    /* NW (-9) */
    m = opp & NOT_H_FILE;
    t = m & ((me & NOT_A_FILE) >> 9);
    t |= m & (t >> 9); t |= m & (t >> 9); t |= m & (t >> 9); t |= m & (t >> 9); t |= m & (t >> 9);
    moves |= empty & ((t & NOT_A_FILE) >> 9);

    return moves;
}

uint64_t othello_flips(uint64_t me, uint64_t opp, int sq) {
    if (sq < 0 || sq >= 64) return 0;
    uint64_t bit = 1ULL << sq;
    if ((me | opp) & bit) return 0;
    uint64_t total = 0;
    uint64_t cand, x;

    /* East (+1) */
    cand = 0; x = (bit & NOT_H_FILE) << 1;
    while (x & opp) { cand |= x; x = (x & NOT_H_FILE) << 1; }
    if (x & me) total |= cand;

    /* West (-1) */
    cand = 0; x = (bit & NOT_A_FILE) >> 1;
    while (x & opp) { cand |= x; x = (x & NOT_A_FILE) >> 1; }
    if (x & me) total |= cand;

    /* South (+8) */
    cand = 0; x = bit << 8;
    while (x & opp) { cand |= x; x <<= 8; }
    if (x & me) total |= cand;

    /* North (-8) */
    cand = 0; x = bit >> 8;
    while (x & opp) { cand |= x; x >>= 8; }
    if (x & me) total |= cand;

    /* SE (+9) */
    cand = 0; x = (bit & NOT_H_FILE) << 9;
    while (x & opp) { cand |= x; x = (x & NOT_H_FILE) << 9; }
    if (x & me) total |= cand;

    /* SW (+7) */
    cand = 0; x = (bit & NOT_A_FILE) << 7;
    while (x & opp) { cand |= x; x = (x & NOT_A_FILE) << 7; }
    if (x & me) total |= cand;

    /* NE (-7) */
    cand = 0; x = (bit & NOT_H_FILE) >> 7;
    while (x & opp) { cand |= x; x = (x & NOT_H_FILE) >> 7; }
    if (x & me) total |= cand;

    /* NW (-9) */
    cand = 0; x = (bit & NOT_A_FILE) >> 9;
    while (x & opp) { cand |= x; x = (x & NOT_A_FILE) >> 9; }
    if (x & me) total |= cand;

    return total;
}

static const int8_t BASE_SQ_W[64] = {
    120, -20,  20,   5,   5,  20, -20, 120,
    -20, -40,  -5,  -5,  -5,  -5, -40, -20,
     20,  -5,  15,   3,   3,  15,  -5,  20,
      5,  -5,   3,   3,   3,   3,  -5,   5,
      5,  -5,   3,   3,   3,   3,  -5,   5,
     20,  -5,  15,   3,   3,  15,  -5,  20,
    -20, -40,  -5,  -5,  -5,  -5, -40, -20,
    120, -20,  20,   5,   5,  20, -20, 120,
};

/* Order preference for alpha-beta move sorting (higher tried first). */
static const int8_t MOVE_ORDER[64] = {
    100, -30,  40,  20,  20,  40, -30, 100,
    -30, -50,  10,   5,   5,  10, -50, -30,
     40,  10,  30,  15,  15,  30,  10,  40,
     20,   5,  15,  10,  10,  15,   5,  20,
     20,   5,  15,  10,  10,  15,   5,  20,
     40,  10,  30,  15,  15,  30,  10,  40,
    -30, -50,  10,   5,   5,  10, -50, -30,
    100, -30,  40,  20,  20,  40, -30, 100,
};

static inline uint64_t adjacent_mask(uint64_t b) {
    uint64_t horiz = ((b & NOT_H_FILE) << 1) | ((b & NOT_A_FILE) >> 1);
    uint64_t all = b | horiz;
    return horiz | (all << 8) | (all >> 8);
}

/* Count contiguous edge discs anchored at occupied corners for `p`. */
static int corner_edge_stable(uint64_t p) {
    int s = 0;
    /* Top-left (0) */
    if (p & (1ULL << 0)) {
        for (int c = 1; c < 7 && (p & (1ULL << c)); c++) s++;
        for (int r = 1; r < 7 && (p & (1ULL << (r * 8))); r++) s++;
    }
    /* Top-right (7) */
    if (p & (1ULL << 7)) {
        for (int c = 6; c > 0 && (p & (1ULL << c)); c--) s++;
        for (int r = 1; r < 7 && (p & (1ULL << (r * 8 + 7))); r++) s++;
    }
    /* Bottom-left (56) */
    if (p & (1ULL << 56)) {
        for (int c = 1; c < 7 && (p & (1ULL << (56 + c))); c++) s++;
        for (int r = 6; r > 0 && (p & (1ULL << (r * 8))); r--) s++;
    }
    /* Bottom-right (63) */
    if (p & (1ULL << 63)) {
        for (int c = 6; c > 0 && (p & (1ULL << (56 + c))); c--) s++;
        for (int r = 6; r > 0 && (p & (1ULL << (r * 8 + 7))); r--) s++;
    }
    return s;
}

static int eval_board(uint64_t me, uint64_t opp) {
    uint64_t occ = me | opp;
    uint64_t empty_mask = ~occ;
    int empties = __builtin_popcountll(empty_mask);

    /* 1. Positional weights with dynamic X/C corner correction */
    int pos = 0;
    uint64_t x = me;
    while (x) { int sq = __builtin_ctzll(x); pos += BASE_SQ_W[sq]; x &= x - 1; }
    x = opp;
    while (x) { int sq = __builtin_ctzll(x); pos -= BASE_SQ_W[sq]; x &= x - 1; }

    /* When a corner is already occupied, remove the negative X/C penalty around it
     * and reward the corner owner for holding adjacent C/X squares. */
    static const int CORNERS[4] = {0, 7, 56, 63};
    static const int C_SQ[4][2] = {{1, 8}, {6, 15}, {48, 57}, {55, 62}};
    static const int X_SQ[4]    = {9, 14, 49, 54};
    for (int i = 0; i < 4; i++) {
        uint64_t cb = 1ULL << CORNERS[i];
        if (occ & cb) {
            int owner = (me & cb) ? 1 : -1;
            /* Cancel the base -20/-40 penalty and give +10 if matching corner owner */
            for (int j = 0; j < 2; j++) {
                uint64_t b = 1ULL << C_SQ[i][j];
                if (me & b)  pos += 20 + (owner > 0 ? 10 : 0);
                if (opp & b) pos -= 20 + (owner < 0 ? 10 : 0);
            }
            uint64_t xb = 1ULL << X_SQ[i];
            if (me & xb)  pos += 40 + (owner > 0 ? 10 : 0);
            if (opp & xb) pos -= 40 + (owner < 0 ? 10 : 0);
        }
    }

    /* 2. Mobility & potential mobility */
    int my_mob = __builtin_popcountll(othello_legal_moves(me, opp));
    int op_mob = __builtin_popcountll(othello_legal_moves(opp, me));
    if (my_mob == 0 && op_mob == 0) {
        int diff = __builtin_popcountll(me) - __builtin_popcountll(opp);
        if (diff > 0) return WIN_BASE + diff * 1000;
        if (diff < 0) return -WIN_BASE + diff * 1000;
        return 0;
    }
    int mob_w = (empties > 20) ? 20 : 12;
    int mob = mob_w * (my_mob - op_mob);

    int my_pot = __builtin_popcountll(adjacent_mask(opp) & empty_mask);
    int op_pot = __builtin_popcountll(adjacent_mask(me) & empty_mask);
    int pot = 5 * (my_pot - op_pot);

    /* 3. Frontier discs (fewer discs adjacent to empty is better) */
    uint64_t adj_empty = adjacent_mask(empty_mask);
    int my_front = __builtin_popcountll(me & adj_empty);
    int op_front = __builtin_popcountll(opp & adj_empty);
    int front = 8 * (op_front - my_front);

    /* 4. Corner-anchored stable edge discs */
    int stab = 25 * (corner_edge_stable(me) - corner_edge_stable(opp));

    /* 5. Disc count (avoid greedy early, reward late) */
    int diff = __builtin_popcountll(me) - __builtin_popcountll(opp);
    int disc = (empties <= 18) ? (4 * diff) : (-1 * diff);

    return pos + mob + pot + front + stab + disc;
}

static int order_moves(uint64_t moves, int tt_sq, int *out_sq) {
    int n = 0;
    int scores[64];
    uint64_t x = moves;
    while (x) {
        int sq = __builtin_ctzll(x);
        x &= x - 1;
        int sc = (sq == tt_sq) ? 1000 : MOVE_ORDER[sq];
        int i = n++;
        while (i > 0 && scores[i - 1] < sc) {
            scores[i] = scores[i - 1];
            out_sq[i] = out_sq[i - 1];
            i--;
        }
        scores[i] = sc;
        out_sq[i] = sq;
    }
    return n;
}

/* Order moves for exact endgame: TT move first, then Fastest-First (fewest opponent moves) for empties >= 6. */
static int order_moves_exact(uint64_t me, uint64_t opp, uint64_t moves, int tt_sq, int empties, int *out_sq) {
    if (empties < 6) {
        return order_moves(moves, tt_sq, out_sq);
    }
    int n = 0;
    int scores[64];
    uint64_t x = moves;
    while (x) {
        int sq = __builtin_ctzll(x);
        x &= x - 1;
        int sc;
        if (sq == tt_sq) {
            sc = 10000;
        } else {
            uint64_t fl = othello_flips(me, opp, sq);
            uint64_t nme = me | (1ULL << sq) | fl;
            uint64_t nopp = opp ^ fl;
            int op_mob = __builtin_popcountll(othello_legal_moves(nopp, nme));
            sc = -op_mob * 32 + MOVE_ORDER[sq];
        }
        int i = n++;
        while (i > 0 && scores[i - 1] < sc) {
            scores[i] = scores[i - 1];
            out_sq[i] = out_sq[i - 1];
            i--;
        }
        scores[i] = sc;
        out_sq[i] = sq;
    }
    return n;
}

static int negamax_exact(Engine *eng, uint64_t me, uint64_t opp, int alpha, int beta, int passed) {
    eng->nodes++;
    uint64_t empty = ~(me | opp);
    int empties = __builtin_popcountll(empty);
    if (empties == 0) {
        return __builtin_popcountll(me) - __builtin_popcountll(opp);
    }
    /* Fast 1-empty leaf shortcut */
    if (empties == 1) {
        int sq = __builtin_ctzll(empty);
        uint64_t fl = othello_flips(me, opp, sq);
        if (fl) {
            int f = __builtin_popcountll(fl);
            return (__builtin_popcountll(me) + 1 + f) - (__builtin_popcountll(opp) - f);
        }
        uint64_t ofl = othello_flips(opp, me, sq);
        if (ofl) {
            int f = __builtin_popcountll(ofl);
            return (__builtin_popcountll(me) - f) - (__builtin_popcountll(opp) + 1 + f);
        }
        return __builtin_popcountll(me) - __builtin_popcountll(opp);
    }

    uint64_t moves = othello_legal_moves(me, opp);
    if (moves == 0) {
        if (passed) {
            return __builtin_popcountll(me) - __builtin_popcountll(opp);
        }
        return -negamax_exact(eng, opp, me, -beta, -alpha, 1);
    }

    uint64_t h = 0;
    int tt_sq = -1;
    int orig_alpha = alpha;
    if (empties >= 6) {
        h = hash_pos(me, opp);
        TTEntry *e = &eng->tt[h & TT_MASK];
        if (e->gen == eng->gen && e->key == h && e->mode == 1 && e->depth >= empties) {
            if (e->flag == TT_EXACT) return e->score;
            if (e->flag == TT_LOWER && e->score > alpha) alpha = e->score;
            else if (e->flag == TT_UPPER && e->score < beta) beta = e->score;
            if (alpha >= beta) return e->score;
            tt_sq = e->best_sq;
        } else if (e->gen == eng->gen && e->key == h) {
            tt_sq = e->best_sq;
        }
    }

    int sqs[64];
    int n = order_moves_exact(me, opp, moves, tt_sq, empties, sqs);
    int best = -100;
    int best_sq = sqs[0];
    for (int i = 0; i < n; i++) {
        int sq = sqs[i];
        uint64_t fl = othello_flips(me, opp, sq);
        uint64_t nme = me | (1ULL << sq) | fl;
        uint64_t nopp = opp ^ fl;
        int sc = -negamax_exact(eng, nopp, nme, -beta, -alpha, 0);
        if (sc > best) {
            best = sc;
            best_sq = sq;
        }
        if (sc > alpha) {
            alpha = sc;
            if (alpha >= beta) break;
        }
    }

    if (empties >= 6) {
        TTEntry *e = &eng->tt[h & TT_MASK];
        e->key = h;
        e->score = best;
        e->gen = eng->gen;
        e->depth = (int8_t)empties;
        e->best_sq = (int8_t)best_sq;
        e->mode = 1;
        e->flag = (best <= orig_alpha) ? TT_UPPER : (best >= beta ? TT_LOWER : TT_EXACT);
    }
    return best;
}

static int negamax_heur(Engine *eng, uint64_t me, uint64_t opp, int depth,
                        int alpha, int beta, int passed) {
    eng->nodes++;
    if (depth <= 0) {
        return eval_board(me, opp);
    }

    uint64_t moves = othello_legal_moves(me, opp);
    if (moves == 0) {
        if (passed) {
            int diff = __builtin_popcountll(me) - __builtin_popcountll(opp);
            if (diff > 0) return WIN_BASE + diff * 1000;
            if (diff < 0) return -WIN_BASE + diff * 1000;
            return 0;
        }
        return -negamax_heur(eng, opp, me, depth, -beta, -alpha, 1);
    }

    uint64_t h = 0;
    int tt_sq = -1;
    int orig_alpha = alpha;
    if (depth >= 2) {
        h = hash_pos(me, opp);
        TTEntry *e = &eng->tt[h & TT_MASK];
        if (e->gen == eng->gen && e->key == h && e->mode == 0 && e->depth >= depth) {
            if (e->flag == TT_EXACT) return e->score;
            if (e->flag == TT_LOWER && e->score > alpha) alpha = e->score;
            else if (e->flag == TT_UPPER && e->score < beta) beta = e->score;
            if (alpha >= beta) return e->score;
            tt_sq = e->best_sq;
        } else if (e->gen == eng->gen && e->key == h) {
            tt_sq = e->best_sq;
        }
    }

    int sqs[64];
    int n = order_moves(moves, tt_sq, sqs);
    int best = -INF_SCORE;
    int best_sq = sqs[0];
    for (int i = 0; i < n; i++) {
        int sq = sqs[i];
        uint64_t fl = othello_flips(me, opp, sq);
        uint64_t nme = me | (1ULL << sq) | fl;
        uint64_t nopp = opp ^ fl;
        int sc = -negamax_heur(eng, nopp, nme, depth - 1, -beta, -alpha, 0);
        if (sc > best) {
            best = sc;
            best_sq = sq;
        }
        if (sc > alpha) {
            alpha = sc;
            if (alpha >= beta) break;
        }
    }

    if (depth >= 2) {
        TTEntry *e = &eng->tt[h & TT_MASK];
        e->key = h;
        e->score = best;
        e->gen = eng->gen;
        e->depth = (int8_t)depth;
        e->best_sq = (int8_t)best_sq;
        e->mode = 0;
        e->flag = (best <= orig_alpha) ? TT_UPPER : (best >= beta ? TT_LOWER : TT_EXACT);
    }
    return best;
}

Engine *othello_engine_new(void) {
    init_zobrist();
    Engine *eng = (Engine *)calloc(1, sizeof(Engine));
    if (eng) eng->gen = 1;
    return eng;
}

void othello_engine_free(Engine *eng) {
    free(eng);
}

void othello_engine_clear(Engine *eng) {
    eng->gen++;
    if (eng->gen == 0) {
        memset(eng->tt, 0, sizeof(eng->tt));
        eng->gen = 1;
    }
    eng->nodes = 0;
}

/* Search all legal moves at root.
 * Returns best square (0..63, tie-break by lexicographically smallest coordinate), or -1 if no legal move.
 * If out_score != NULL, stores best score (exact disc diff in [-64, 64] if exact mode, else heuristic score).
 * If out_is_exact != NULL, stores 1 if solved exactly, 0 otherwise.
 * If out_all_scores != NULL (length 64), fills exact/heuristic score for every legal move (and -INF_SCORE for illegal).
 */
int othello_best_move(Engine *eng, uint64_t me, uint64_t opp, int depth, int exact_empties,
                      int *out_score, int *out_is_exact, int *out_all_scores) {
    uint64_t moves = othello_legal_moves(me, opp);
    if (out_all_scores) {
        for (int i = 0; i < 64; i++) out_all_scores[i] = -INF_SCORE;
    }
    if (moves == 0) {
        if (out_score) *out_score = 0;
        if (out_is_exact) *out_is_exact = 0;
        return -1;
    }

    /* O(1) generation bump makes every root search a pure deterministic function of (me, opp, depth, exact_empties). */
    othello_engine_clear(eng);

    int empties = __builtin_popcountll(~(me | opp));
    int is_exact = (empties <= exact_empties) ? 1 : 0;
    if (out_is_exact) *out_is_exact = is_exact;

    int sqs[64];
    int n = order_moves(moves, -1, sqs);

    int best_sq = sqs[0];
    int best_sc = -INF_SCORE;
    int full_window = (out_all_scores != NULL);

    if (is_exact) {
        int alpha = -65;
        for (int i = 0; i < n; i++) {
            int sq = sqs[i];
            uint64_t fl = othello_flips(me, opp, sq);
            uint64_t nme = me | (1ULL << sq) | fl;
            uint64_t nopp = opp ^ fl;
            /* Use alpha-1 when not collecting all scores so ties are preserved for deterministic lex tie-break. */
            int sc = -negamax_exact(eng, nopp, nme, -65, full_window ? 65 : -(alpha - 1), 0);
            if (out_all_scores) out_all_scores[sq] = sc;
            if (sc > best_sc || (sc == best_sc && lex_rank(sq) < lex_rank(best_sq))) {
                best_sc = sc;
                best_sq = sq;
                if (sc > alpha) alpha = sc;
            }
        }
    } else {
        int alpha = -INF_SCORE;
        for (int i = 0; i < n; i++) {
            int sq = sqs[i];
            uint64_t fl = othello_flips(me, opp, sq);
            uint64_t nme = me | (1ULL << sq) | fl;
            uint64_t nopp = opp ^ fl;
            int beta_bound = full_window ? INF_SCORE : (alpha > -INF_SCORE ? -(alpha - 1) : INF_SCORE);
            int sc = -negamax_heur(eng, nopp, nme, depth - 1, -INF_SCORE, beta_bound, 0);
            if (out_all_scores) out_all_scores[sq] = sc;
            if (sc > best_sc || (sc == best_sc && lex_rank(sq) < lex_rank(best_sq))) {
                best_sc = sc;
                best_sq = sq;
                if (sc > alpha) alpha = sc;
            }
        }
    }

    if (out_score) *out_score = best_sc;
    return best_sq;
}

/* Fast deterministic baselines */
int othello_greedy_move(uint64_t me, uint64_t opp) {
    uint64_t moves = othello_legal_moves(me, opp);
    if (!moves) return -1;
    int best_sq = -1, best_flips = -1;
    while (moves) {
        int sq = __builtin_ctzll(moves);
        moves &= moves - 1;
        int f = __builtin_popcountll(othello_flips(me, opp, sq));
        if (f > best_flips || (f == best_flips && lex_rank(sq) < lex_rank(best_sq))) {
            best_flips = f;
            best_sq = sq;
        }
    }
    return best_sq;
}

int othello_positional_move(uint64_t me, uint64_t opp) {
    uint64_t moves = othello_legal_moves(me, opp);
    if (!moves) return -1;
    int best_sq = -1, best_w = -INF_SCORE;
    while (moves) {
        int sq = __builtin_ctzll(moves);
        moves &= moves - 1;
        int w = BASE_SQ_W[sq];
        if (w > best_w || (w == best_w && lex_rank(sq) < lex_rank(best_sq))) {
            best_w = w;
            best_sq = sq;
        }
    }
    return best_sq;
}
