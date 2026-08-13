# DAT_TGN-aligned EAGLE baseline

This adapter runs EAGLE-Structure under the DAT_TGN ORCID protocol.

It keeps the official EAGLE temporal-PPR scoring rule, but replaces the
official sampled-negative evaluation with DAT_TGN full-candidate ranking:

- company prediction ranks all 20,000 companies;
- role prediction ranks all 25 roles;
- validation tuning uses train_until=42 and eval_time=43, i.e. 2013;
- final M=1 test uses train_until=43 and horizon=1, i.e. 2014;
- runtime evaluation users are limited with DAT_TGN_TEST_USER_LIMIT or
  DAT_TGN_VAL_USER_LIMIT.

## AutoDL usage

From the DAT-TGN project root:

```bash
cd /path/to/DAT-TGN
unzip -o eagle_dat_tgn_official.zip
chmod +x eagle_dat_tgn_official/*.sh
```

First run a small smoke check:

```bash
conda activate eagle
bash eagle_dat_tgn_official/run_eagle_dat_tgn_smoke.sh
```

Then run validation tuning:

```bash
export DAT_TGN_VAL_USER_LIMIT=50000
bash eagle_dat_tgn_official/run_eagle_dat_tgn_val2013_official.sh
```

Finally run the 2014 test with the best validation parameters:

```bash
export DAT_TGN_TEST_USER_LIMIT=50000
bash eagle_dat_tgn_official/run_eagle_dat_tgn_test2014_official.sh
```

Outputs are written under:

```text
eagle_dat_tgn_official/results/
```

The default validation grid is intentionally moderate:

```text
topk: 50,100
alpha: 0.5,0.9
beta: 0.5,0.8
```

You can override it before running validation:

```bash
export DAT_TGN_EAGLE_TOPK_LIST=30,50,100
export DAT_TGN_EAGLE_ALPHA_LIST=0.3,0.5,0.9
export DAT_TGN_EAGLE_BETA_LIST=0.3,0.5,0.8
bash eagle_dat_tgn_official/run_eagle_dat_tgn_val2013_official.sh
```
