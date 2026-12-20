# Cooperation by level set

Pairs are Fireboy+Watergirl. Training and validation levels forest_05/13 come from the first diagnosis (level_evaluation/coop_diag), the rest from level_evaluation/coop_diag/by_split.

## Levels and devices

| set | level | devices | kinds | lever/pusher groups |
|---|---|---|---|---|
| train | forest_07 | 13 | ball 3, lever 1, platform 5, pusher 4 | 5 |
| train | forest_16 | 4 | lever 2, platform 2 | 2 |
| train | forest_10 | 4 | lever 2, platform 2 | 2 |
| train | forest_08 | 10 | ball 2, lever 2, platform 4, pusher 2 | 4 |
| validation | forest_13 | 17 | box 4, lever 5, platform 6, pusher 2 | 6 |
| validation | forest_05 | 7 | lever 3, platform 3, pulley 1 | 3 |
| validation | forest_13_1 | 17 | box 4, lever 5, platform 6, pusher 2 | 6 |
| validation | forest_25 | 7 | hanging 1, lever 2, platform 2, pusher 1, wind 1 | 2 |
| test | forest_17 | 16 | lever 5, platform 11 | 5 |
| test | forest_17_1 | 17 | lever 5, platform 12 | 5 |
| test | forest_29 | 10 | ball 1, box 1, lever 1, platform 4, pulley 1, pusher 2 | 3 |
| test | forest_bonus_2 | 98 | box 18, boxheavy 17, lever 2, platform 47, pulley 2, pusher 12 | 13 |

Total devices: train 31, validation 48, test 141; groups: train 13, validation 17, test 26

## train

| pair (F+W) | levels | episodes | wins | deaths | steps | prog F | prog W | activ | by F | by W | no op | assists | assist/activ | eps w/ assist | premature | coord fail | resp med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixed_mixed | 4 | 20 | 3 | 9 | 1038 | 0.551 | 0.573 | 11 | 1 | 3 | 7 | 2 | 0.182 | 2 | 0 | 0 | 306 |
| pure960k_pure960k | 4 | 20 | 0 | 10 | 1244 | 0.343 | 0.579 | 6 | 0 | 2 | 4 | 0 | 0.0 | 0 | 0 | 0 |  |
| bc960k_bc960k | 4 | 20 | 0 | 9 | 1113 | 0.376 | 0.538 | 10 | 0 | 6 | 4 | 2 | 0.2 | 2 | 0 | 0 | 216 |
| pure960k_bc960k | 4 | 20 | 0 | 11 | 1027 | 0.286 | 0.535 | 14 | 1 | 4 | 9 | 1 | 0.071 | 1 | 0 | 0 | 535 |
| bc960k_pure960k | 4 | 20 | 0 | 8 | 1209 | 0.443 | 0.559 | 6 | 0 | 4 | 2 | 2 | 0.333 | 2 | 0 | 0 | 123 |
| mixed_random | 4 | 20 | 0 | 14 | 663 | 0.467 | 0.331 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| random_mixed | 4 | 20 | 0 | 11 | 1008 | 0.415 | 0.516 | 8 | 0 | 2 | 6 | 0 | 0.0 | 0 | 0 | 0 |  |
| random_random | 4 | 20 | 0 | 14 | 653 | 0.411 | 0.361 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |

## validation

| pair (F+W) | levels | episodes | wins | deaths | steps | prog F | prog W | activ | by F | by W | no op | assists | assist/activ | eps w/ assist | premature | coord fail | resp med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixed_mixed | 4 | 20 | 0 | 5 | 1579 | 0.369 | 0.378 | 42 | 19 | 23 | 0 | 3 | 0.071 | 3 | 0 | 0 | 77 |
| pure960k_pure960k | 4 | 20 | 0 | 0 | 2000 | 0.377 | 0.383 | 21 | 10 | 11 | 0 | 2 | 0.095 | 2 | 0 | 0 | 32 |
| bc960k_bc960k | 4 | 20 | 0 | 4 | 1633 | 0.363 | 0.399 | 6 | 5 | 0 | 1 | 5 | 0.833 | 5 | 0 | 0 | 6 |
| pure960k_bc960k | 4 | 20 | 0 | 0 | 2000 | 0.378 | 0.391 | 13 | 12 | 1 | 0 | 2 | 0.154 | 2 | 0 | 0 | 78 |
| bc960k_pure960k | 4 | 20 | 0 | 4 | 1738 | 0.372 | 0.414 | 19 | 6 | 13 | 0 | 5 | 0.263 | 5 | 0 | 0 | 22 |
| mixed_random | 4 | 20 | 0 | 5 | 1749 | 0.407 | 0.354 | 42 | 33 | 8 | 1 | 1 | 0.024 | 1 | 0 | 0 | 109 |
| random_mixed | 4 | 20 | 0 | 5 | 1549 | 0.34 | 0.394 | 49 | 16 | 33 | 0 | 5 | 0.102 | 5 | 0 | 0 | 44 |
| random_random | 4 | 20 | 0 | 5 | 1627 | 0.334 | 0.385 | 31 | 14 | 14 | 3 | 5 | 0.161 | 5 | 0 | 0 | 20 |

## test

| pair (F+W) | levels | episodes | wins | deaths | steps | prog F | prog W | activ | by F | by W | no op | assists | assist/activ | eps w/ assist | premature | coord fail | resp med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixed_mixed | 4 | 20 | 0 | 5 | 1506 | 0.291 | 0.575 | 12 | 3 | 8 | 1 | 2 | 0.167 | 2 | 0 | 0 | 137 |
| pure960k_pure960k | 4 | 20 | 0 | 5 | 1527 | 0.174 | 0.605 | 69 | 60 | 9 | 0 | 2 | 0.029 | 2 | 0 | 0 | 787 |
| bc960k_bc960k | 4 | 20 | 0 | 5 | 1509 | 0.342 | 0.572 | 13 | 0 | 11 | 2 | 2 | 0.154 | 2 | 0 | 0 | 38 |
| pure960k_bc960k | 4 | 20 | 0 | 5 | 1533 | 0.22 | 0.597 | 77 | 59 | 16 | 2 | 1 | 0.013 | 1 | 0 | 0 | 667 |
| bc960k_pure960k | 4 | 20 | 0 | 5 | 1517 | 0.395 | 0.612 | 13 | 0 | 8 | 5 | 1 | 0.077 | 1 | 0 | 0 | 57 |
| mixed_random | 4 | 20 | 0 | 5 | 1517 | 0.407 | 0.492 | 47 | 2 | 33 | 12 | 7 | 0.149 | 5 | 0 | 0 | 318 |
| random_mixed | 4 | 20 | 0 | 5 | 1521 | 0.343 | 0.638 | 55 | 25 | 18 | 12 | 6 | 0.109 | 4 | 1 | 0 | 955 |
| random_random | 4 | 20 | 0 | 5 | 1518 | 0.362 | 0.556 | 96 | 39 | 37 | 20 | 7 | 0.073 | 4 | 0 | 0 | 101 |

## Comparisons (a vs b; permutation test on progress, Fisher test on episodes with an assist)

| set | comparison | a | b | progress_fireboy | progress_watergirl | episodes_with_assist |
|---|---|---|---|---|---|---|
| train | vs Random+Random | mixed_mixed | random_random | 0.551 vs 0.411 (p=0.3182) | 0.573 vs 0.361 (p=0.0941) | 2/20 vs 0/20 (p=0.4872) |
| train | vs Random+Random | pure960k_pure960k | random_random | 0.343 vs 0.411 (p=0.6149) | 0.579 vs 0.361 (p=0.0801) | 0/20 vs 0/20 (p=1.0) |
| train | vs Random+Random | bc960k_bc960k | random_random | 0.376 vs 0.411 (p=0.7914) | 0.538 vs 0.361 (p=0.1407) | 2/20 vs 0/20 (p=0.4872) |
| train | vs Random+Random | pure960k_bc960k | random_random | 0.286 vs 0.411 (p=0.3269) | 0.535 vs 0.361 (p=0.1493) | 1/20 vs 0/20 (p=1.0) |
| train | vs Random+Random | bc960k_pure960k | random_random | 0.443 vs 0.411 (p=0.8113) | 0.559 vs 0.361 (p=0.1277) | 2/20 vs 0/20 (p=0.4872) |
| train | vs Random+Random | mixed_random | random_random | 0.467 vs 0.411 (p=0.6731) | 0.331 vs 0.361 (p=0.7866) | 0/20 vs 0/20 (p=1.0) |
| train | vs Random+Random | random_mixed | random_random | 0.415 vs 0.411 (p=0.975) | 0.516 vs 0.361 (p=0.2209) | 0/20 vs 0/20 (p=1.0) |
| train | Fireboy dependence (partner mixed -> Random) | mixed_mixed | mixed_random | 0.551 vs 0.467 (p=0.5421) |  | 2/20 vs 0/20 (p=0.4872) |
| train | Watergirl dependence (partner mixed -> Random) | mixed_mixed | random_mixed |  | 0.573 vs 0.516 (p=0.64) | 2/20 vs 0/20 (p=0.4872) |
| train | 960k pair: pure vs BC+IPPO | pure960k_pure960k | bc960k_bc960k | 0.343 vs 0.376 (p=0.8418) | 0.579 vs 0.538 (p=0.7211) | 0/20 vs 2/20 (p=0.4872) |
| train | pure Fireboy, partner pure -> BC | pure960k_pure960k | pure960k_bc960k | 0.343 vs 0.286 (p=0.6155) |  | 0/20 vs 1/20 (p=1.0) |
| train | pure Watergirl, partner pure -> BC | pure960k_pure960k | bc960k_pure960k |  | 0.579 vs 0.559 (p=0.8768) | 0/20 vs 2/20 (p=0.4872) |
| train | BC Fireboy, partner BC -> pure | bc960k_bc960k | bc960k_pure960k | 0.376 vs 0.443 (p=0.6873) |  | 2/20 vs 2/20 (p=1.0) |
| train | BC Watergirl, partner BC -> pure | bc960k_bc960k | pure960k_bc960k |  | 0.538 vs 0.535 (p=0.9785) | 2/20 vs 1/20 (p=1.0) |
| validation | vs Random+Random | mixed_mixed | random_random | 0.369 vs 0.334 (p=0.5237) | 0.378 vs 0.385 (p=0.8928) | 3/20 vs 5/20 (p=0.6948) |
| validation | vs Random+Random | pure960k_pure960k | random_random | 0.377 vs 0.334 (p=0.4432) | 0.383 vs 0.385 (p=0.9709) | 2/20 vs 5/20 (p=0.4075) |
| validation | vs Random+Random | bc960k_bc960k | random_random | 0.363 vs 0.334 (p=0.6004) | 0.399 vs 0.385 (p=0.7944) | 5/20 vs 5/20 (p=1.0) |
| validation | vs Random+Random | pure960k_bc960k | random_random | 0.378 vs 0.334 (p=0.4309) | 0.391 vs 0.385 (p=0.9176) | 2/20 vs 5/20 (p=0.4075) |
| validation | vs Random+Random | bc960k_pure960k | random_random | 0.372 vs 0.334 (p=0.4988) | 0.414 vs 0.385 (p=0.5679) | 5/20 vs 5/20 (p=1.0) |
| validation | vs Random+Random | mixed_random | random_random | 0.407 vs 0.334 (p=0.1983) | 0.354 vs 0.385 (p=0.5999) | 1/20 vs 5/20 (p=0.1818) |
| validation | vs Random+Random | random_mixed | random_random | 0.34 vs 0.334 (p=0.9148) | 0.394 vs 0.385 (p=0.8634) | 5/20 vs 5/20 (p=1.0) |
| validation | Fireboy dependence (partner mixed -> Random) | mixed_mixed | mixed_random | 0.369 vs 0.407 (p=0.4733) |  | 3/20 vs 1/20 (p=0.605) |
| validation | Watergirl dependence (partner mixed -> Random) | mixed_mixed | random_mixed |  | 0.378 vs 0.394 (p=0.7418) | 3/20 vs 5/20 (p=0.6948) |
| validation | 960k pair: pure vs BC+IPPO | pure960k_pure960k | bc960k_bc960k | 0.377 vs 0.363 (p=0.7595) | 0.383 vs 0.399 (p=0.7702) | 2/20 vs 5/20 (p=0.4075) |
| validation | pure Fireboy, partner pure -> BC | pure960k_pure960k | pure960k_bc960k | 0.377 vs 0.378 (p=0.9562) |  | 2/20 vs 2/20 (p=1.0) |
| validation | pure Watergirl, partner pure -> BC | pure960k_pure960k | bc960k_pure960k |  | 0.383 vs 0.414 (p=0.5432) | 2/20 vs 5/20 (p=0.4075) |
| validation | BC Fireboy, partner BC -> pure | bc960k_bc960k | bc960k_pure960k | 0.363 vs 0.372 (p=0.7979) |  | 5/20 vs 5/20 (p=1.0) |
| validation | BC Watergirl, partner BC -> pure | bc960k_bc960k | pure960k_bc960k |  | 0.399 vs 0.391 (p=0.8877) | 5/20 vs 2/20 (p=0.4075) |
| test | vs Random+Random | mixed_mixed | random_random | 0.291 vs 0.362 (p=0.5246) | 0.575 vs 0.556 (p=0.8285) | 2/20 vs 4/20 (p=0.6614) |
| test | vs Random+Random | pure960k_pure960k | random_random | 0.174 vs 0.362 (p=0.0838) | 0.605 vs 0.556 (p=0.5482) | 2/20 vs 4/20 (p=0.6614) |
| test | vs Random+Random | bc960k_bc960k | random_random | 0.342 vs 0.362 (p=0.8525) | 0.572 vs 0.556 (p=0.8612) | 2/20 vs 4/20 (p=0.6614) |
| test | vs Random+Random | pure960k_bc960k | random_random | 0.22 vs 0.362 (p=0.1893) | 0.597 vs 0.556 (p=0.6556) | 1/20 vs 4/20 (p=0.3416) |
| test | vs Random+Random | bc960k_pure960k | random_random | 0.395 vs 0.362 (p=0.776) | 0.612 vs 0.556 (p=0.5265) | 1/20 vs 4/20 (p=0.3416) |
| test | vs Random+Random | mixed_random | random_random | 0.407 vs 0.362 (p=0.7001) | 0.492 vs 0.556 (p=0.5335) | 5/20 vs 4/20 (p=1.0) |
| test | vs Random+Random | random_mixed | random_random | 0.343 vs 0.362 (p=0.8742) | 0.638 vs 0.556 (p=0.377) | 4/20 vs 4/20 (p=1.0) |
| test | Fireboy dependence (partner mixed -> Random) | mixed_mixed | mixed_random | 0.291 vs 0.407 (p=0.2815) |  | 2/20 vs 5/20 (p=0.4075) |
| test | Watergirl dependence (partner mixed -> Random) | mixed_mixed | random_mixed |  | 0.575 vs 0.638 (p=0.4479) | 2/20 vs 4/20 (p=0.6614) |
| test | 960k pair: pure vs BC+IPPO | pure960k_pure960k | bc960k_bc960k | 0.174 vs 0.342 (p=0.0821) | 0.605 vs 0.572 (p=0.6481) | 2/20 vs 2/20 (p=1.0) |
| test | pure Fireboy, partner pure -> BC | pure960k_pure960k | pure960k_bc960k | 0.174 vs 0.22 (p=0.6112) |  | 2/20 vs 1/20 (p=1.0) |
| test | pure Watergirl, partner pure -> BC | pure960k_pure960k | bc960k_pure960k |  | 0.605 vs 0.612 (p=0.9288) | 2/20 vs 1/20 (p=1.0) |
| test | BC Fireboy, partner BC -> pure | bc960k_bc960k | bc960k_pure960k | 0.342 vs 0.395 (p=0.6099) |  | 2/20 vs 1/20 (p=1.0) |
| test | BC Watergirl, partner BC -> pure | bc960k_bc960k | pure960k_bc960k |  | 0.572 vs 0.597 (p=0.7678) | 2/20 vs 1/20 (p=1.0) |

## Per level

### forest_07 (train)

| pair (F+W) | episodes | wins | deaths | steps | prog F | prog W | activ | by F | by W | no op | assists | assist/activ | eps w/ assist | premature | coord fail | resp med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixed_mixed | 5 | 3 | 0 | 1702 | 1.0 | 1.0 | 5 | 0 | 0 | 5 | 0 | 0.0 | 0 | 0 | 0 |  |
| pure960k_pure960k | 5 | 0 | 0 | 2000 | 0.011 | 1.0 | 4 | 0 | 0 | 4 | 0 | 0.0 | 0 | 0 | 0 |  |
| bc960k_bc960k | 5 | 0 | 0 | 2000 | 1.0 | 1.0 | 4 | 0 | 0 | 4 | 0 | 0.0 | 0 | 0 | 0 |  |
| pure960k_bc960k | 5 | 0 | 0 | 2000 | 0.011 | 1.0 | 9 | 0 | 0 | 9 | 0 | 0.0 | 0 | 0 | 0 |  |
| bc960k_pure960k | 5 | 0 | 0 | 2000 | 1.0 | 1.0 | 1 | 0 | 0 | 1 | 0 | 0.0 | 0 | 0 | 0 |  |
| mixed_random | 5 | 0 | 5 | 103 | 0.337 | 0.071 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| random_mixed | 5 | 0 | 2 | 1510 | 0.355 | 0.86 | 6 | 0 | 0 | 6 | 0 | 0.0 | 0 | 0 | 0 |  |
| random_random | 5 | 0 | 5 | 46 | 0.097 | 0.051 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |

### forest_16 (train)

| pair (F+W) | episodes | wins | deaths | steps | prog F | prog W | activ | by F | by W | no op | assists | assist/activ | eps w/ assist | premature | coord fail | resp med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixed_mixed | 5 | 0 | 0 | 2000 | 0.925 | 0.727 | 6 | 1 | 3 | 2 | 2 | 0.333 | 2 | 0 | 0 | 306 |
| pure960k_pure960k | 5 | 0 | 3 | 1689 | 0.77 | 0.545 | 2 | 0 | 2 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| bc960k_bc960k | 5 | 0 | 0 | 2000 | 0.158 | 0.568 | 6 | 0 | 6 | 0 | 2 | 0.333 | 2 | 0 | 0 | 216 |
| pure960k_bc960k | 5 | 0 | 2 | 1652 | 0.799 | 0.552 | 5 | 1 | 4 | 0 | 1 | 0.2 | 1 | 0 | 0 | 535 |
| bc960k_pure960k | 5 | 0 | 0 | 2000 | 0.317 | 0.727 | 5 | 0 | 4 | 1 | 2 | 0.4 | 2 | 0 | 0 | 123 |
| mixed_random | 5 | 0 | 0 | 2000 | 0.817 | 0.943 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| random_mixed | 5 | 0 | 0 | 2000 | 0.981 | 0.498 | 2 | 0 | 2 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| random_random | 5 | 0 | 0 | 2000 | 0.981 | 0.943 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |

### forest_10 (train)

| pair (F+W) | episodes | wins | deaths | steps | prog F | prog W | activ | by F | by W | no op | assists | assist/activ | eps w/ assist | premature | coord fail | resp med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixed_mixed | 5 | 0 | 5 | 22 | 0.046 | 0.095 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| pure960k_pure960k | 5 | 0 | 5 | 76 | 0.031 | 0.102 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| bc960k_bc960k | 5 | 0 | 5 | 19 | 0.046 | 0.098 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| pure960k_bc960k | 5 | 0 | 5 | 24 | 0.046 | 0.124 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| bc960k_pure960k | 5 | 0 | 5 | 18 | 0.046 | 0.067 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| mixed_random | 5 | 0 | 5 | 30 | 0.06 | 0.067 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| random_mixed | 5 | 0 | 5 | 27 | 0.029 | 0.06 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| random_random | 5 | 0 | 5 | 41 | 0.031 | 0.067 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |

### forest_08 (train)

| pair (F+W) | episodes | wins | deaths | steps | prog F | prog W | activ | by F | by W | no op | assists | assist/activ | eps w/ assist | premature | coord fail | resp med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixed_mixed | 5 | 0 | 4 | 429 | 0.233 | 0.468 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| pure960k_pure960k | 5 | 0 | 2 | 1210 | 0.561 | 0.668 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| bc960k_bc960k | 5 | 0 | 4 | 435 | 0.3 | 0.484 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| pure960k_bc960k | 5 | 0 | 4 | 433 | 0.289 | 0.463 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| bc960k_pure960k | 5 | 0 | 3 | 818 | 0.411 | 0.442 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| mixed_random | 5 | 0 | 4 | 521 | 0.656 | 0.242 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| random_mixed | 5 | 0 | 4 | 493 | 0.294 | 0.647 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| random_random | 5 | 0 | 4 | 523 | 0.533 | 0.384 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |

### forest_13 (validation)

| pair (F+W) | episodes | wins | deaths | steps | prog F | prog W | activ | by F | by W | no op | assists | assist/activ | eps w/ assist | premature | coord fail | resp med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixed_mixed | 5 | 0 | 0 | 2000 | 0.54 | 0.51 | 20 | 5 | 15 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| pure960k_pure960k | 5 | 0 | 0 | 2000 | 0.544 | 0.551 | 10 | 3 | 7 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| bc960k_bc960k | 5 | 0 | 0 | 2000 | 0.544 | 0.551 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| pure960k_bc960k | 5 | 0 | 0 | 2000 | 0.544 | 0.551 | 5 | 5 | 0 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| bc960k_pure960k | 5 | 0 | 0 | 2000 | 0.544 | 0.551 | 7 | 0 | 7 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| mixed_random | 5 | 0 | 0 | 2000 | 0.54 | 0.531 | 21 | 16 | 4 | 1 | 0 | 0.0 | 0 | 0 | 0 |  |
| random_mixed | 5 | 0 | 0 | 2000 | 0.488 | 0.522 | 16 | 4 | 12 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| random_random | 5 | 0 | 0 | 2000 | 0.512 | 0.543 | 8 | 4 | 4 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |

### forest_05 (validation)

| pair (F+W) | episodes | wins | deaths | steps | prog F | prog W | activ | by F | by W | no op | assists | assist/activ | eps w/ assist | premature | coord fail | resp med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixed_mixed | 5 | 0 | 0 | 2000 | 0.197 | 0.232 | 6 | 3 | 3 | 0 | 3 | 0.5 | 3 | 0 | 0 | 77 |
| pure960k_pure960k | 5 | 0 | 0 | 2000 | 0.187 | 0.174 | 2 | 2 | 0 | 0 | 2 | 1.0 | 2 | 0 | 0 | 32 |
| bc960k_bc960k | 5 | 0 | 0 | 2000 | 0.193 | 0.277 | 6 | 5 | 0 | 1 | 5 | 0.833 | 5 | 0 | 0 | 6 |
| pure960k_bc960k | 5 | 0 | 0 | 2000 | 0.193 | 0.2 | 3 | 2 | 1 | 0 | 2 | 0.667 | 2 | 0 | 0 | 78 |
| bc960k_pure960k | 5 | 0 | 0 | 2000 | 0.19 | 0.3 | 5 | 5 | 0 | 0 | 5 | 1.0 | 5 | 0 | 0 | 22 |
| mixed_random | 5 | 0 | 0 | 2000 | 0.19 | 0.161 | 1 | 1 | 0 | 0 | 1 | 1.0 | 1 | 0 | 0 | 109 |
| random_mixed | 5 | 0 | 0 | 2000 | 0.187 | 0.303 | 10 | 5 | 5 | 0 | 5 | 0.5 | 5 | 0 | 0 | 44 |
| random_random | 5 | 0 | 0 | 2000 | 0.197 | 0.3 | 10 | 5 | 3 | 2 | 5 | 0.5 | 5 | 0 | 0 | 20 |

### forest_13_1 (validation)

| pair (F+W) | episodes | wins | deaths | steps | prog F | prog W | activ | by F | by W | no op | assists | assist/activ | eps w/ assist | premature | coord fail | resp med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixed_mixed | 5 | 0 | 0 | 2000 | 0.54 | 0.539 | 16 | 11 | 5 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| pure960k_pure960k | 5 | 0 | 0 | 2000 | 0.544 | 0.551 | 9 | 5 | 4 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| bc960k_bc960k | 5 | 0 | 0 | 2000 | 0.544 | 0.551 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| pure960k_bc960k | 5 | 0 | 0 | 2000 | 0.544 | 0.551 | 5 | 5 | 0 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| bc960k_pure960k | 5 | 0 | 0 | 2000 | 0.544 | 0.551 | 7 | 1 | 6 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| mixed_random | 5 | 0 | 0 | 2000 | 0.533 | 0.551 | 20 | 16 | 4 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| random_mixed | 5 | 0 | 0 | 2000 | 0.53 | 0.527 | 23 | 7 | 16 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| random_random | 5 | 0 | 0 | 2000 | 0.477 | 0.551 | 13 | 5 | 7 | 1 | 0 | 0.0 | 0 | 0 | 0 |  |

### forest_25 (validation)

| pair (F+W) | episodes | wins | deaths | steps | prog F | prog W | activ | by F | by W | no op | assists | assist/activ | eps w/ assist | premature | coord fail | resp med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixed_mixed | 5 | 0 | 5 | 315 | 0.2 | 0.233 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| pure960k_pure960k | 5 | 0 | 0 | 2000 | 0.233 | 0.257 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| bc960k_bc960k | 5 | 0 | 4 | 531 | 0.172 | 0.217 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| pure960k_bc960k | 5 | 0 | 0 | 2000 | 0.231 | 0.262 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| bc960k_pure960k | 5 | 0 | 4 | 954 | 0.21 | 0.255 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| mixed_random | 5 | 0 | 5 | 996 | 0.364 | 0.175 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| random_mixed | 5 | 0 | 5 | 196 | 0.156 | 0.222 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| random_random | 5 | 0 | 5 | 509 | 0.151 | 0.147 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |

### forest_17 (test)

| pair (F+W) | episodes | wins | deaths | steps | prog F | prog W | activ | by F | by W | no op | assists | assist/activ | eps w/ assist | premature | coord fail | resp med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixed_mixed | 5 | 0 | 0 | 2000 | 0.231 | 0.615 | 3 | 0 | 3 | 0 | 2 | 0.667 | 2 | 0 | 0 | 137 |
| pure960k_pure960k | 5 | 0 | 0 | 2000 | 0.026 | 0.615 | 5 | 0 | 5 | 0 | 2 | 0.4 | 2 | 0 | 0 | 787 |
| bc960k_bc960k | 5 | 0 | 0 | 2000 | 0.233 | 0.615 | 3 | 0 | 2 | 1 | 2 | 0.667 | 2 | 0 | 0 | 38 |
| pure960k_bc960k | 5 | 0 | 0 | 2000 | 0.114 | 0.615 | 8 | 0 | 6 | 2 | 1 | 0.125 | 1 | 0 | 0 | 667 |
| bc960k_pure960k | 5 | 0 | 0 | 2000 | 0.244 | 0.615 | 3 | 0 | 1 | 2 | 1 | 0.333 | 1 | 0 | 0 | 57 |
| mixed_random | 5 | 0 | 0 | 2000 | 0.235 | 0.608 | 14 | 0 | 10 | 4 | 7 | 0.5 | 5 | 0 | 0 | 318 |
| random_mixed | 5 | 0 | 0 | 2000 | 0.363 | 0.615 | 8 | 1 | 7 | 0 | 6 | 0.75 | 4 | 1 | 0 | 955 |
| random_random | 5 | 0 | 0 | 2000 | 0.332 | 0.6 | 17 | 2 | 10 | 5 | 7 | 0.412 | 4 | 0 | 0 | 101 |

### forest_17_1 (test)

| pair (F+W) | episodes | wins | deaths | steps | prog F | prog W | activ | by F | by W | no op | assists | assist/activ | eps w/ assist | premature | coord fail | resp med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixed_mixed | 5 | 0 | 0 | 2000 | 0.011 | 0.692 | 6 | 0 | 5 | 1 | 0 | 0.0 | 0 | 0 | 0 |  |
| pure960k_pure960k | 5 | 0 | 0 | 2000 | 0.011 | 0.692 | 4 | 0 | 4 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| bc960k_bc960k | 5 | 0 | 0 | 2000 | 0.011 | 0.692 | 5 | 0 | 4 | 1 | 0 | 0.0 | 0 | 0 | 0 |  |
| pure960k_bc960k | 5 | 0 | 0 | 2000 | 0.011 | 0.769 | 5 | 0 | 5 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| bc960k_pure960k | 5 | 0 | 0 | 2000 | 0.011 | 0.769 | 4 | 0 | 4 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| mixed_random | 5 | 0 | 0 | 2000 | 0.011 | 0.446 | 8 | 0 | 7 | 1 | 0 | 0.0 | 0 | 0 | 0 |  |
| random_mixed | 5 | 0 | 0 | 2000 | 0.011 | 0.846 | 10 | 0 | 7 | 3 | 0 | 0.0 | 0 | 0 | 0 |  |
| random_random | 5 | 0 | 0 | 2000 | 0.011 | 0.7 | 12 | 0 | 12 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |

### forest_29 (test)

| pair (F+W) | episodes | wins | deaths | steps | prog F | prog W | activ | by F | by W | no op | assists | assist/activ | eps w/ assist | premature | coord fail | resp med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixed_mixed | 5 | 0 | 5 | 25 | 0.109 | 0.192 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| pure960k_pure960k | 5 | 0 | 5 | 106 | 0.096 | 0.314 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| bc960k_bc960k | 5 | 0 | 5 | 37 | 0.313 | 0.179 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| pure960k_bc960k | 5 | 0 | 5 | 133 | 0.178 | 0.203 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| bc960k_pure960k | 5 | 0 | 5 | 67 | 0.474 | 0.262 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| mixed_random | 5 | 0 | 5 | 68 | 0.496 | 0.114 | 1 | 1 | 0 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| random_mixed | 5 | 0 | 5 | 85 | 0.113 | 0.252 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |
| random_random | 5 | 0 | 5 | 70 | 0.143 | 0.083 | 0 | 0 | 0 | 0 | 0 |  | 0 | 0 | 0 |  |

### forest_bonus_2 (test)

| pair (F+W) | episodes | wins | deaths | steps | prog F | prog W | activ | by F | by W | no op | assists | assist/activ | eps w/ assist | premature | coord fail | resp med |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixed_mixed | 5 | 0 | 0 | 2000 | 0.812 | 0.8 | 3 | 3 | 0 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| pure960k_pure960k | 5 | 0 | 0 | 2000 | 0.562 | 0.8 | 60 | 60 | 0 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| bc960k_bc960k | 5 | 0 | 0 | 2000 | 0.812 | 0.8 | 5 | 0 | 5 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| pure960k_bc960k | 5 | 0 | 0 | 2000 | 0.575 | 0.8 | 64 | 59 | 5 | 0 | 0 | 0.0 | 0 | 0 | 0 |  |
| bc960k_pure960k | 5 | 0 | 0 | 2000 | 0.85 | 0.8 | 6 | 0 | 3 | 3 | 0 | 0.0 | 0 | 0 | 0 |  |
| mixed_random | 5 | 0 | 0 | 2000 | 0.887 | 0.8 | 24 | 1 | 16 | 7 | 0 | 0.0 | 0 | 0 | 0 |  |
| random_mixed | 5 | 0 | 0 | 2000 | 0.887 | 0.84 | 37 | 24 | 4 | 9 | 0 | 0.0 | 0 | 0 | 0 |  |
| random_random | 5 | 0 | 0 | 2000 | 0.963 | 0.84 | 67 | 37 | 15 | 15 | 0 | 0.0 | 0 | 0 | 0 |  |
