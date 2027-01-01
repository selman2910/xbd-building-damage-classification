| Model | Split | Macro-F1 | Accuracy | Recall no-damage | Recall minor-damage | Recall major-damage | Recall destroyed |
|---|---|---|---|---|---|---|---|
| majority | val | 0.2062 | 0.7019 | 1.000 | 0.000 | 0.000 | 0.000 |
| majority | test | 0.2161 | 0.7611 | 1.000 | 0.000 | 0.000 | 0.000 |
| rf | val | 0.3940 | 0.7476 | 0.990 | 0.004 | 0.149 | 0.324 |
| rf | test | 0.4089 | 0.7965 | 0.990 | 0.016 | 0.100 | 0.393 |
| cnn_a_post | val | 0.7045 | 0.8241 | 0.869 | 0.542 | 0.689 | 0.868 |
| cnn_a_post | test | 0.7164 | 0.8406 | 0.859 | 0.721 | 0.643 | 0.937 |
| cnn_b_siamese | val | 0.7209 | 0.8277 | 0.869 | 0.641 | 0.682 | 0.831 |
| cnn_b_siamese | test | 0.7176 | 0.8365 | 0.854 | 0.764 | 0.618 | 0.915 |

Per-disaster macro-F1 (test; macro over classes present in that disaster)

| Disaster | n | majority | rf | cnn_a_post | cnn_b_siamese |
|---|---|---|---|---|---|
| guatemala-volcano | 228 | 0.499 | 0.499 | 0.470 | 0.482 |
| hurricane-florence | 1002 | 0.211 | 0.234 | 0.496 | 0.498 |
| hurricane-harvey | 3206 | 0.199 | 0.339 | 0.523 | 0.463 |
| hurricane-matthew | 1517 | 0.086 | 0.205 | 0.498 | 0.479 |
| hurricane-michael | 3562 | 0.194 | 0.215 | 0.500 | 0.476 |
| mexico-earthquake | 4450 | 0.250 | 0.250 | 0.248 | 0.249 |
| midwest-flooding | 1508 | 0.248 | 0.330 | 0.409 | 0.456 |
| palu-tsunami | 5053 | 0.295 | 0.524 | 0.711 | 0.697 |
| santa-rosa-wildfire | 1741 | 0.210 | 0.418 | 0.527 | 0.517 |
| socal-fire | 1356 | 0.227 | 0.237 | 0.439 | 0.487 |