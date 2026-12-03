| Hidden_family | Train_benign | Train_attack | Train_attack_share_pct | Train_by_family | Benign_test | Hidden_test | Seen_attack_test | Hidden_share_of_hidden_plus_benign_pct |
|---|---|---|---|---|---|---|---|---|
| flooding | 70959 | 70959 | 50.0 | portscan=60,000; bot=1,638; patator=7,633; web_attack=1,688 | 200000 | 321626 | 19081 | 61.7 |
| portscan | 70959 | 70959 | 50.0 | flooding=60,000; bot=1,638; patator=7,633; web_attack=1,688 | 200000 | 90130 | 22282 | 31.1 |
| bot | 129321 | 129321 | 50.0 | flooding=60,000; portscan=60,000; patator=7,633; web_attack=1,688 | 200000 | 1948 | 38771 | 1.0 |
| patator | 123326 | 123326 | 50.0 | flooding=60,000; portscan=60,000; bot=1,638; web_attack=1,688 | 200000 | 9150 | 37564 | 4.4 |
| web_attack | 129271 | 129271 | 50.0 | flooding=60,000; portscan=60,000; bot=1,638; patator=7,633 | 200000 | 2143 | 38626 | 1.1 |