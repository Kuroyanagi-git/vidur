# μprefill / μdecode の簡易フィッティング

`data/profiling/compute/{device}/{model}/mlp.csv` と `attention.csv` から、1 回の forward 時間を少数の係数で表します。ベンチマークの各行は、batch とトークン長を指定してカーネルを 1 回計った時間です。到着過程も待ち行列もなく、MaxBatch 超過や KV 不足が起きた点は含みません。載らない組み合わせは計測前に除かれ、decode の batch は 1 から 128 までを入力として振っています。

同じ条件を繰り返したときのばらつき（std / median）は運用域でおおよそ 1% です。DES では乱数は到着側（到着間隔、入力長、出力長）に置き、μ は状態が決まればこの式で計算します。

## 層あたりの時間

時間の単位はミリ秒です。係数は device、model、tensor parallel（TP）ごとに 1 組です。

| 項 | 式 | 入力 |
| --- | --- | --- |
| GEMM と norm、add | `a * n + b` | `n` はその反復の active token 数 |
| prefill attention | `alpha * c * (c + k) + delta` | `c` は chunk 長、`k` は既存 KV 長 |
| decode attention | `beta * B * k + epsilon` | `B` は decode 件数、`k` はコンテキスト長 |

GEMM に含めるカーネルは `attn_pre_proj`、`attn_post_proj`、`attn_rope`、二つの layernorm、`mlp_up_proj`、`mlp_act`、`mlp_down_proj`、`add` の median です。

pipeline parallel が 1 のとき、反復時間は層あたりの時間に層数 `num_layers` を掛けたものです。

prefill だけ、prefix なし、chunk 長 `P` の 1 反復:

```text
μ_prefill(P) = num_layers * (a * P + b + alpha * P^2 + delta)
```

decode だけ、batch `B`、コンテキスト `k`:

```text
μ_token(B, k) = num_layers * (a * B + b + beta * B * k + epsilon)
```

リクエスト全体の μ は、そのリクエストが通った反復時間の和です。prefill を chunk 長 `C` で切る場合は、各 chunk の `c` とそこまでの `k` で上式を足します。最初の出力トークンは最後の prefill 反復で出るので、その後の decode 反復数は出力長から 1 を引いた数です。同居するリクエストがいると `n` と `B` が変わるため、同じ入力長でも μ は変わります。

## 係数の当て方

最小二乗で当てます。`coefficients.csv` の `fit` 列が次の 2 通りです。

| `fit` | 使う点 |
| --- | --- |
| `all` | そのプロファイルの全点 |
| `operating` | GEMM は `n >= 128`、prefill は `c >= 256`、decode は `B >= 8` かつ `k >= 256` |

飽和曲線（`plot_mu_saturation.py`）は `operating` の傾きを使い、decode の切片だけは合成した実測反復時間に合わせて引き直します。`b + epsilon` を層数倍した切片は、実測の反復時間より低く出るためです。その引き直した切片は `accuracy/` には無く、`analysis_output/curves/knee_summary.csv` の `t0_ms` です。`t0_component_sum_ms` が `num_layers * (b + epsilon)` です。

knee はスループット `B / μ_token` が天井の半分になる batch で、`t0 / t1` です。`t1 = num_layers * (a + beta * k)` です。

## 実行

リポジトリルートで実行します。出力先 `analysis_output/` は Git に含まれません。

```bash
python analysis/compare_mu_formula.py --output analysis_output/accuracy
python analysis/plot_mu_saturation.py --output analysis_output/curves
```

1 組に絞る例:

```bash
python analysis/compare_mu_formula.py --device a100 --model meta-llama/Llama-2-7b-hf --tp 1
```

## `analysis_output/accuracy` の読み方

### `coefficients.csv`

1 行が「device × model × TP × fit」の係数です。

| 列 | 意味 |
| --- | --- |
| `device` | `a100`、`h100`、`a40` |
| `model` | Hugging Face のモデル名 |
| `tp` | tensor parallel。行はこの次数のプロファイルだけを使って当てたもの |
| `block_size` | attention CSV で採用した paged attention のブロックサイズ。複数あるときは最頻値 |
| `num_layers` | モデルの層数。CSV には無いので `vidur.config.model_config` の値 |
| `fit` | `all` または `operating` |
| `a_ms_per_token` | GEMM の傾き `a`（ミリ秒 / トークン / 層） |
| `b_ms` | GEMM の切片 `b`（ミリ秒 / 層） |
| `alpha` | prefill attention の係数。`c * (c + k)` に掛かる |
| `delta_ms` | prefill attention の切片（ミリ秒 / 層） |
| `beta` | decode attention の係数。`B * k` に掛かる |
| `epsilon_ms` | decode attention の切片（ミリ秒 / 層） |

A100、Llama-2-7B、TP=1、`operating` の例:

```text
a = 0.001998    b = 0.0862
alpha = 1.565e-7    delta = 0.0538
beta = 8.297e-6     epsilon = 0.0703
num_layers = 32
```

プロンプト 512 トークンを 1 回で prefill する時間は、おおよそ

```text
32 * (0.001998 * 512 + 0.0862 + 1.565e-7 * 512^2 + 0.0538) ≈ 39 ミリ秒
```

です。

### `errors.csv`

1 行が「どの部品を、どの範囲で、何% ずれたか」です。同じプロファイルについて `fit` と `component` と `region` の組み合わせが並びます。

| 列 | 意味 |
| --- | --- |
| `fit` | その行の予測に使った係数。`operating` の係数を全点に当てた行もある |
| `component` | 下の表 |
| `region` | 誤差を集計した点の範囲 |
| `n_points` | その範囲の点数 |
| `mape_pct` | 絶対パーセント誤差の平均 |
| `median_ape_pct` | 絶対パーセント誤差の中央値。小さい batch の外れに引きずられにくい |

`component`:

| 値 | 実測 | 予測 |
| --- | --- | --- |
| `gemm` | 上記 8 カーネルの median の和 | `a * n + b` |
| `attn_prefill` | `time_stats.attn_prefill.median` | `alpha * c * (c + k) + delta` |
| `attn_decode` | `time_stats.attn_decode.median` | `beta * B * k + epsilon` |
| `composed_prefill` | 同じトークン数の GEMM 実測と prefill attention 実測の和 | その 2 つの式の和 |
| `composed_decode` | 同じ batch の GEMM 実測と decode attention 実測の和 | その 2 つの式の和 |

`composed_*` が、1 層分の μ に相当する比較です。GEMM の実測はトークン数の格子上にあるので、attention の `n` や `B` がその格子の内側にある点だけを補間して比べています。

見る行の目安は `fit = operating` かつ次の範囲です。

| 見たいもの | `component` | `region` |
| --- | --- | --- |
| prefill の運用域 | `composed_prefill` | `chunk>=512` |
| decode の運用域 | `composed_decode` | `batch>=32` |
| 小さい batch も含めた全体 | 同じ component | `all` |

`all` の decode は batch 1 付近の起動オーバーヘッドで MAPE が大きくなります。中央値 `median_ape_pct` も一緒に見てください。

A100、Llama-2-7B、TP=1、`operating` では、`composed_prefill` の `chunk>=512` が MAPE 2.5%（中央値 1.7%）、`composed_decode` の `batch>=32` が MAPE 9.5%（中央値 8.5%）です。全 69 プロファイルでは、prefill のこの行が MAPE 2〜9%（中央 3.3%）、decode が 3〜32%（中央 9.5%）です。A40 の大きいモデルで decode のずれが大きくなります。

## 曲線の出力

`python analysis/plot_mu_saturation.py` は `analysis_output/curves/` に次を書きます。

| ファイル | 内容 |
| --- | --- |
| `knee_summary.csv` | コンテキストごとの `t0_ms`、`t1_ms`、knee の batch、スループット天井、KV に入る件数 |
| `decode_curves.csv` | batch を振ったときの `mu_token_ms` とスループット |
| `prefill_curves.csv` | プロンプト長を振ったときの `mu_prefill_ms` |
| `plots/*.svg` | 上の曲線。decode の点はプロファイル実測、線は式 |

`memory_batch_cap` が 0 の行は、その TP では重みがデバイスメモリの 9 割に入りません。待ち行列はこの曲線には入っていません。
