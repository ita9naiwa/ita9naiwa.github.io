# Chapter 6 extra practice problems

These four problems are new in the English edition of chapter 6, matching chapter Practice problems 1, 2, 3, and 11. The other seven problems (4 to 10) live in `problems/ex06_swizzle_banks.md`.

Run the tests from the book root with `python -m pytest -q exercises/test_practice_ch06_extra.py`. Find the step-by-step solutions in `solutions/ex06_extra_solutions.md`.

Bank model: Shared memory has 32 banks, each 4 B wide (4 B/bank). A byte address gives its word number as `address ÷ 4` and its bank as `word mod 32`.

When two lanes (threads in a 32-thread warp) read the same word, they share one read (a **broadcast**). When lanes read different words in one bank, the hardware serializes those reads (a **bank conflict**).

## Worked example: one swizzled offset by hand

`Swizzle<3,3,3>` permutes a byte address by applying bitwise exclusive-or (XOR) from bits [8:6] into bits [5:3] while leaving the lowest 3 bits unchanged. Take the byte address 0x1A8 (decimal 424, binary `1 1010 1000`). Practice 11 applies `Swizzle<3,3,3>` to FP16 element offsets instead.

1. Bits [5:3] of 424 are `101` (decimal 5).
2. Bits [8:6] of 424 are `110` (decimal 6).
3. XOR: `101` XOR `110` = `011`.
4. Put `011` into bits [5:3]. The other bits stay the same. The new offset is binary 1 1001 1000, which is 0x198 (decimal 408).

Try the same steps on two offsets: 0x0C0 and 0x2F8. Write each step with its binary value. The answers are 0x0D8 for 0x0C0 and 0x2E0 for 0x2F8.

## Practice 1 (★): Read the bank of each address from its bits

Shared memory has 32 banks, and each bank is 4 B wide. Work out the bank of these six byte addresses: 0, 4, 36, 128, 300, and 516 B.

(a) What is the bank of each address?

(b) If one warp reads all six addresses in one phase (one 128 B shared memory pass), and every address is a different word, what is the conflict degree (the largest number of distinct words hitting one bank)?

(c) Write bits 6 to 2 of address 300. Do they give its bank?

## Practice 2 (★): A 4-bank toy tile: which row pitch removes the column conflict?

Use a toy shared memory with 4 banks of 4 B words, where word `w` lives in bank `w mod 4`. Store a 4-row tile row by row.

The row pitch `P` is the number of words from one row start to the next, so element `(r, c)` sits at word `P · r + c`.

Lane r reads column c = 1. So lane 0 reads (0, 1), lane 1 reads (1, 1), and so on.

(a) Pitch P = 4. What is the bank of each lane, and what is the conflict degree?

(b) Pitch P = 5. Answer the same two questions.

(c) Pitch P = 6. Answer the same two questions.

## Practice 3 (★★): Paper swizzle: Swizzle<1,1,2> on a 2 × 4 chunk tile

Take a tile with 2 rows and 4 chunks per row, where each chunk holds 2 elements. The element offset is `o = 8r + 2k + e`, with row `r` in {0, 1}, chunk `k` in {0, 1, 2, 3}, and element `e` in {0, 1}.

This toy has 4 bank groups. The bank group of offset `o` is `(o ÷ 2) mod 4`, which equals `k` before the swizzle.

The swizzle `Swizzle<1,1,2>` keeps bit 0 (the element inside the chunk) and XORs bit 3 (the row bit) into bit 1 (the low bit of `k`).

As a formula, the swizzled offset is `o XOR ((o AND 8) ÷ 4)`, where `(o AND 8) ÷ 4` shifts bit 3 down to bit 1.

(a) Column k = 0. Take the offsets of rows 0 and 1 (e = 0). Write the 4 bits, the XOR, and the bank group before and after the swizzle.

(b) Row 1, all four chunks (k = 0 to 3). Are the bank groups still different after the swizzle?

(c) Column k = 1, rows 0 and 1. What is the conflict degree before and after the swizzle?

## Practice 11 (★★★★★): Compose a layout with a swizzle: one swizzle, two layouts, two offsets

A tile of 8 rows and 64 columns of FP16 elements uses `Swizzle<3,3,3>`. The team compares row-major and column-major layouts to pick the better one.

Row-major is `(8, 64):(64, 1)` with offset `64r + c`, and column-major is `(8, 64):(1, 8)` with offset `r + 8c`.

CuTe applies the layout first and the swizzle second. So the physical offset is Swizzle(Layout(r, c)).

Answer these questions for the coordinates (1, 0), (3, 2), (5, 18), and (7, 63).

(a) For row-major, find the offset before the swizzle and the physical offset after it.

(b) Do the same for column-major.

(c) Which bits of the offset hold the row number in each layout? Use this to explain the different results.
