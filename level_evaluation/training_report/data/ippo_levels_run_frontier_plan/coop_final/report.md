# Partner replacement and chance

Runs: bc960k_bc960k, bc960k_pure960k, final_final, final_idle, final_random, idle_final, idle_mixed, mixed_idle, mixed_mixed, mixed_random, pure960k_bc960k, pure960k_pure960k, random_final, random_mixed, random_random.
Levels: forest_07, forest_13, forest_10, forest_08, forest_05.

| run | wins | deaths | steps | prog F | prog W | activ | by F | by W | assists | eps w/ assist | premature | coord fail |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bc960k_bc960k | 0 | 9 | 1291 | 0.417 | 0.482 | 10 | 5 | 0 | 5 | 5 | 0 | 0 |
| bc960k_pure960k | 0 | 8 | 1367 | 0.438 | 0.472 | 13 | 5 | 7 | 5 | 5 | 0 | 0 |
| final_final | 5 | 7 | 1093 | 0.472 | 0.477 | 20 | 15 | 4 | 5 | 5 | 0 | 0 |
| final_idle | 0 | 6 | 1525 | 0.497 | 0.0 | 28 | 26 | 0 | 0 | 0 | 0 | 0 |
| final_random | 0 | 15 | 895 | 0.313 | 0.251 | 28 | 20 | 5 | 3 | 3 | 0 | 0 |
| idle_final | 0 | 5 | 1616 | 0.0 | 0.524 | 4 | 0 | 4 | 0 | 0 | 0 | 0 |
| idle_mixed | 0 | 5 | 1608 | 0.0 | 0.527 | 10 | 0 | 10 | 0 | 0 | 0 | 0 |
| mixed_idle | 0 | 7 | 1456 | 0.477 | 0.0 | 21 | 18 | 0 | 0 | 0 | 0 | 0 |
| mixed_mixed | 3 | 9 | 1231 | 0.403 | 0.461 | 31 | 8 | 18 | 3 | 3 | 0 | 0 |
| mixed_random | 0 | 14 | 931 | 0.357 | 0.214 | 22 | 17 | 4 | 1 | 1 | 0 | 0 |
| pure960k_bc960k | 0 | 9 | 1291 | 0.216 | 0.468 | 17 | 7 | 1 | 2 | 2 | 0 | 0 |
| pure960k_pure960k | 0 | 7 | 1457 | 0.267 | 0.499 | 16 | 5 | 7 | 2 | 2 | 0 | 0 |
| random_final | 0 | 13 | 1113 | 0.261 | 0.487 | 13 | 8 | 2 | 5 | 5 | 0 | 0 |
| random_mixed | 0 | 11 | 1206 | 0.271 | 0.479 | 32 | 9 | 17 | 5 | 5 | 0 | 0 |
| random_random | 0 | 14 | 922 | 0.274 | 0.269 | 18 | 9 | 7 | 5 | 5 | 0 | 0 |

## Comparisons (a vs b; permutation test on per-episode progress, Fisher test on episodes with an assist and wins)

| comparison | a | b | progress fireboy | progress watergirl | episodes with assist | wins |
|---|---|---|---|---|---|---|
| bc960k: against two random roles (chance) | bc960k_bc960k | random_random | 0.417 vs 0.274 (p=0.1174) | 0.482 vs 0.269 (p=0.0102) | 5/25 vs 5/25 (p=1.0) | 0/25 vs 0/25 (p=1.0) |
| final: against two random roles (chance) | final_final | random_random | 0.472 vs 0.274 (p=0.0361) | 0.477 vs 0.269 (p=0.0234) | 5/25 vs 5/25 (p=1.0) | 5/25 vs 0/25 (p=0.0502) |
| final Fireboy: partner final -> random | final_final | final_random | 0.472 vs 0.313 (p=0.1083) |  | 5/25 vs 3/25 (p=0.7019) | 5/25 vs 0/25 (p=0.0502) |
| final Watergirl: partner final -> random | final_final | random_final |  | 0.477 vs 0.487 (p=0.9241) | 5/25 vs 5/25 (p=1.0) | 5/25 vs 0/25 (p=0.0502) |
| final Fireboy: partner final -> idle | final_final | final_idle | 0.472 vs 0.497 (p=0.8265) |  | 5/25 vs 0/25 (p=0.0502) | 5/25 vs 0/25 (p=0.0502) |
| final Watergirl: partner final -> idle | final_final | idle_final |  | 0.477 vs 0.524 (p=0.665) | 5/25 vs 0/25 (p=0.0502) | 5/25 vs 0/25 (p=0.0502) |
| mixed: against two random roles (chance) | mixed_mixed | random_random | 0.403 vs 0.274 (p=0.1611) | 0.461 vs 0.269 (p=0.0242) | 3/25 vs 5/25 (p=0.7019) | 3/25 vs 0/25 (p=0.2347) |
| mixed Fireboy: partner mixed -> random | mixed_mixed | mixed_random | 0.403 vs 0.357 (p=0.633) |  | 3/25 vs 1/25 (p=0.6092) | 3/25 vs 0/25 (p=0.2347) |
| mixed Watergirl: partner mixed -> random | mixed_mixed | random_mixed |  | 0.461 vs 0.479 (p=0.8582) | 3/25 vs 5/25 (p=0.7019) | 3/25 vs 0/25 (p=0.2347) |
| mixed Fireboy: partner mixed -> idle | mixed_mixed | mixed_idle | 0.403 vs 0.477 (p=0.4883) |  | 3/25 vs 0/25 (p=0.2347) | 3/25 vs 0/25 (p=0.2347) |
| mixed Watergirl: partner mixed -> idle | mixed_mixed | idle_mixed |  | 0.461 vs 0.527 (p=0.5193) | 3/25 vs 0/25 (p=0.2347) | 3/25 vs 0/25 (p=0.2347) |
| pure960k: against two random roles (chance) | pure960k_pure960k | random_random | 0.267 vs 0.274 (p=0.9266) | 0.499 vs 0.269 (p=0.0094) | 2/25 vs 5/25 (p=0.4174) | 0/25 vs 0/25 (p=1.0) |

## Recorded demonstrations (reference for play that cooperates)

| file | level | source | reproduced | groups | activations | assists | premature_releases | door_arrival_gap |
|---|---|---|---|---|---|---|---|---|
| forest_01_20261218_084145.npz | forest_01 | replay:demonstrations\full_clear.json | True | 2 | 5 | 1 | 0 | 41 |
| forest_04_20261218_091134.npz | forest_04 | keyboard | True | 2 | 2 | 2 | 0 | 94 |
| forest_12_20261219_004634.npz | forest_12 | policy:ippo_levels_run_20261218_120820_916737\checkpoints\step_000400000_u00782_final.pt | True | 0 | 0 | 0 | 0 | 372 |
| forest_12_20261219_004727.npz | forest_12 | policy:ippo_levels_run_20261218_120820_916737\checkpoints\step_000400000_u00782_final.pt | False | 0 | 0 | 0 | 0 | 8 |
| forest_12_20261219_004748.npz | forest_12 | policy:ippo_levels_run_20261218_120820_916737\checkpoints\step_000400000_u00782_final.pt | False | 0 | 0 | 0 | 0 |  |
| forest_14_20261218_090741.npz | forest_14 | keyboard | False | 0 | 0 | 0 | 0 |  |

Overall: {'files': 6, 'replayed': 6, 'reproduced': 3, 'files_with_groups': 2, 'activations': 7, 'assists': 3, 'files_with_assist': 2}
