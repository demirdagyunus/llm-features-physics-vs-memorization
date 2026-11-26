# AI4I 2020 split protocol

The seed count is **20** (`0` through `19`). Few-shot samples are drawn from the stratified training pool. Each `(n, seed)` pair has its own stream and contains at least 2 positives.

## Mode counts

| Mode | Rows |
|---|---:|
| TWF | 46 |
| HDF | 115 |
| PWF | 95 |
| OSF | 98 |
| RNF | 19 |
| Machine failure | 339 |

Rows where the OR of the five modes differs from `Machine failure`: **27**.
Rows where the OR of the process modes differs from the target: **9**.

### Mismatched rows

```
 UDI Product ID Type  Machine failure  TWF  HDF  PWF  OSF  RNF
1222     M16081    M                0    0    0    0    0    1
1303     L48482    L                0    0    0    0    0    1
1438     H30851    H                1    0    0    0    0    0
1749     H31162    H                0    0    0    0    0    1
2073     L49252    L                0    0    0    0    0    1
2560     L49739    L                0    0    0    0    0    1
2750     M17609    M                1    0    0    0    0    0
3066     M17925    M                0    0    0    0    0    1
3453     H32866    H                0    0    0    0    0    1
4045     M18904    M                1    0    0    0    0    0
4685     M19544    M                1    0    0    0    0    0
5472     L52651    L                0    0    0    0    0    1
5490     L52669    L                0    0    0    0    0    1
5496     H34909    H                0    0    0    0    0    1
5510     L52689    L                0    0    0    0    0    1
5537     M20396    M                1    0    0    0    0    0
5554     L52733    L                0    0    0    0    0    1
5640     L52819    L                0    0    0    0    0    1
5942     L53121    L                1    0    0    0    0    0
6092     L53271    L                0    0    0    0    0    1
6479     L53658    L                1    0    0    0    0    0
6914     L54093    L                0    0    0    0    0    1
6961     L54140    L                0    0    0    0    0    1
7489     L54668    L                0    0    0    0    0    1
7869     H37282    H                0    0    0    0    0    1
8507     L55686    L                1    0    0    0    0    0
9016     L56195    L                1    0    0    0    0    0
```

### RNF rows

```
 UDI Product ID Type  Machine failure  TWF  HDF  PWF  OSF  RNF
1222     M16081    M                0    0    0    0    0    1
1303     L48482    L                0    0    0    0    0    1
1749     H31162    H                0    0    0    0    0    1
2073     L49252    L                0    0    0    0    0    1
2560     L49739    L                0    0    0    0    0    1
3066     M17925    M                0    0    0    0    0    1
3453     H32866    H                0    0    0    0    0    1
3612     L50791    L                1    1    0    0    0    1
5472     L52651    L                0    0    0    0    0    1
5490     L52669    L                0    0    0    0    0    1
5496     H34909    H                0    0    0    0    0    1
5510     L52689    L                0    0    0    0    0    1
5554     L52733    L                0    0    0    0    0    1
5640     L52819    L                0    0    0    0    0    1
6092     L53271    L                0    0    0    0    0    1
6914     L54093    L                0    0    0    0    0    1
6961     L54140    L                0    0    0    0    0    1
7489     L54668    L                0    0    0    0    0    1
7869     H37282    H                0    0    0    0    0    1
```

## Splits

Indices are row positions in `data/modeling.csv`. Row order matches the raw file.

| Protocol | Train rows | Train failures | Test rows | Test failures |
|---|---:|---:|---:|---:|
| Stratified 30%, seed 0 | 7000 | 237 | 3000 | 102 |
| UDI block, last 30% | 7000 | 278 | 3000 | 61 |
| L+M -> H | 8997 | 318 | 1003 | 21 |

| n | Expected positives | P(X<2) | Mean | Min | Max | Std | Mean draws |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 2.17 | 0.358 | 3.20 | 2 | 7 | 1.47 | 1.60 |
| 128 | 4.33 | 0.067 | 4.45 | 2 | 8 | 1.82 | 1.15 |
| 256 | 8.67 | 0.001 | 8.20 | 3 | 13 | 2.65 | 1.00 |
| 512 | 17.33 | 0.000 | 17.05 | 12 | 23 | 2.89 | 1.00 |
