# μprefill / μdecode の簡易フィッティング

`data/profiling/compute/{device}/{model}/mlp.csv` と `attention.csv` から、1 回の forward 時間を少数の係数で表します。ベンチマークの各行は、batch とトークン長を指定した 1 条件です。到着過程も待ち行列もなく、MaxBatch 超過や KV 不足が起きた点は含みません。載らない組み合わせは計測前に除かれ、decode の batch は 1 から 128 までを入力として振っています。

DES では乱数は到着側（到着間隔、入力長、出力長）に置き、μ は状態が決まればこの式で計算します。

## 1 行の中身

各行の `mean`、`median`、`std` などは、同じ条件を繰り返した時間の統計です。簡易式も Random Forest も `median` を使います。1 回だけ遅い実行があっても、典型的な時間の位置がそちらへ動かないためです。operating 域では `std / median` がおおよそ 1% なので、`mean` と `median` はほぼ同じです。差が出るのは、起動がたまに伸びる小さい batch です。

attention の 1 行は、ウォームアップ 2 回を捨てたあとの forward 5 回です（`vidur/profiling/attention/attention_wrapper.py` の `ACTIVE_STEPS`）。GEMM の 1 行は、ウォームアップ 1 回のあと、同じブロックを 20 回繰り返した時間です（`vidur/profiling/mlp/mlp_wrapper.py`）。同じ `(B, k)` の行が CSV に複数あるときだけ、読み込み時にそれらの median を平均して 1 点にします。曲線の切片 `t0` に使う median は別で、繰り返しではなく operating 域の点ごとの残差の中央値です。

その行の `k` は、batch 内の全リクエストで同じ値です。decode は全系列に同じ `kv_cache_size` を与え、prefill は batch 1 件です。進捗がばらついたリクエストの平均を、計測の時点で取っているのではありません。実行時に進捗が違う batch は、各リクエストの KV 長の平均を 1 つの `k` にして、この格子を引きます。式は `k` について直線なので、平均を入れた時間は、各リクエストの時間を平均したものと一致します。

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

## `k` と active token

`k` は、その反復の開始時点で、リクエスト 1 件の KV cache に既にあるトークン数です。処理中の全リクエストの KV を足した数でも、入力長そのものでも、出力長そのものでもありません。

入力長 `P`、出力長 `D`、chunk 長 `C` の 1 件は次のように進みます。

| 反復 | `c` または batch | `k` |
| --- | --- | --- |
| prefill の各 chunk | その chunk のトークン数 `c`（最後の chunk は端数） | その chunk より前に処理済みのトークン数。prefix がなければ 0、`C`、`2C` と増える |
| 最後の prefill | 上と同じ | 上と同じ。この反復で最初の出力トークンが出る |
| その後の decode | その反復に載った decode 件数 `B` | 入力長に、そこまでに生成したトークン数を足したコンテキスト長。`P + 1` から始まり、1 反復ごとに 1 増えて `P + D - 1` で終わる |

decode の回数は `D - 1` です。`k` の値は出力長 `D` ではありません。`D` は何回 decode するかを決めるだけで、各回の `k` はほぼ入力長の大きさです。

batch に decode が複数あるとき、簡易式の `k` は各リクエストのコンテキスト長の平均です。Vidur の実行時間予測も、decode 完了済みリクエストの `num_processed_tokens` の平均を使います。入力 1024、出力 1024 のリクエストが 102 件、すべて decode 中で生成の進みが一様なら、各 `k` はおよそ 1024 から 2048 の間で、平均は `1024 + 512 = 1536` です。`k = 1024` は全員が decode を始めた直後、`k = 2048` は全員が最後のトークンを出す直前です。図では `k = 1024` と `k = 2048` の中間を見ます。

batch 全体の KV トークン数はおよそ `B * k` で、decode attention の `beta * B * k` にすでに入っています。この合計を `k` に入れると、件数 `B` を二重に数えます。

prefill のプロファイルは batch 1 件です。簡易式は chunk ごとの `c` と、その chunk 自身の `k` で計算して足します。同じ反復に prefill が複数あるとき、Vidur の Random Forest は各リクエストの `k` を合計し、chunk 長は二乗和の平方根にして表を引きます。簡易式とその集約は別です。

GEMM の `n` は、その反復で行列積が走る active token 数です。prefill chunk の合計に、decode なら 1 リクエストあたり 1 トークンを足したものです。KV に載っているトークン数とは別です。decode では `n = B` で、`k` よりずっと小さいのが普通です。

KV プール全体の使用率（確保済みブロック / 総ブロック）は、この式に入りません。空きが足りるかで、スケジューラがリクエストを待たせるか、batch に載せるか、preempt するかを決めます。同じ `B` と同じ各リクエストの `k` なら、プールが 30% でも 90% でもその反復の時間は同じです。使用率が高いと載る件数が減って `B` と `n` が変わり、preempt されたリクエストは prefill からやり直します。待ち時間と余分な反復は、μ の外で経過時間に足されます。

## 係数の当て方

device、model、TP ごとに、実測 median へ最小二乗を 3 本独立に当て、係数 6 個を得ます。`a` は切片ではなく GEMM の傾きです。切片は `b`、`delta`、`epsilon` の 3 つです。

| 係数 | 実測 | 回帰 |
| --- | --- | --- |
| `a`, `b` | `mlp.csv` のうち、その TP・ヘッド数・埋め込み次元の行。`attn_pre_proj`、`attn_post_proj`、`attn_rope`、二つの layernorm、`mlp_up_proj`、`mlp_act`、`mlp_down_proj`、`add` の median を足す | トークン数 `n` に対して `a * n + b` |
| `alpha`, `delta` | `attention.csv` で `prefill_chunk_size > 0` の行。`time_stats.attn_prefill.median` | `c * (c + k)` に対して `alpha * c * (c + k) + delta` |
| `beta`, `epsilon` | `prefill_chunk_size == 0` の行。`time_stats.attn_decode.median` | `B * k` に対して `beta * B * k + epsilon` |

pipeline parallel が 1 の反復時間は、上の GEMM と該当する attention を足して `num_layers` を掛けたものです。層数は CSV に無く、モデル定義の値です。

この 6 個に入らないものは、TP の all-reduce、pipeline の send/recv、CPU 上の schedule と sampler、待ち行列、KV プールの使用率、preempt 後のやり直しです。TP が 2 以上の通信時間は、下の「TP が 2 以上の通信」で all-reduce の直線として足します。

`coefficients.csv` の `fit` 列が次の 2 通りです。

| `fit` | 使う点 |
| --- | --- |
| `all` | そのプロファイルの全点 |
| `operating` | GEMM は `n >= 128`、prefill は `c >= 256`、decode は `B >= 8` かつ `k >= 256` |

飽和曲線（`plot_mu_saturation.py`）は `operating` の傾きを使い、decode の切片だけは合成した実測反復時間に合わせて引き直します。`b + epsilon` を層数倍した切片は、実測の反復時間より低く出るためです。その引き直した切片は `accuracy/` には無く、`analysis_output/curves/knee_summary.csv` の `t0_ms` です。`t0_component_sum_ms` が `num_layers * (b + epsilon)` です。

knee とスループットの天井は、この直線を batch 無限大まで延ばしたときの値です。ベンチマークの最大 batch（128）の実測を頭打ちとして読んだ数ではありません。計測範囲ではカーネル時間は batch にほぼ比例したままで、スループットが横ばいになる点は CSV にありません。

```text
μ_token(B, k) = t0 + t1 * B
throughput(B) = B / μ_token * 1000  →  B を大きくすると 1000 / t1
```

`t1 = num_layers * (a + beta * k)` は、operating 域の実測に当てた傾きです。`a` は GEMM、`beta` は decode attention の最小二乗です。`t0` は曲線用に引き直した切片で、その傾きを保ったまま、合成した実測反復時間との残差の中央値です（`knee_summary.csv` の `t0_ms`）。天井は `1000 / t1` トークン/秒です。knee はスループットがこの天井の半分、つまり `1000 / (2 * t1)` になる batch で、直線なら `t0 / t1` に一意に決まります。図の点は実測、線と knee と天井の数値はこの直線です。KV に入る件数 `memory_batch_cap` はデバイスメモリからの別の上限で、スループットの天井ではありません。

## TP が 2 以上の通信

計算の 6 係数は、TP ごとに compute のプロファイルから既に当たっています。TP=1 では通信項は 0 です。TP が 2 以上のときは、`data/profiling/network/{network}/all_reduce.csv` の median をメッセージサイズの直線で足します。

```text
size_bytes = n * 2 * embedding_dim
T_ar(n) = q + p * size_bytes
```

`n` はその反復の active token 数、`embedding_dim` は隠れ次元、`2` は fp16 のバイト数です。Vidur は層の中で attention の後と MLP の後に 1 回ずつこの時間を足し、さらに設定の起動オーバーヘッド（既定 0.02 ミリ秒、`nccl_cpu_launch_overhead_ms`）を足します。pipeline parallel が 1 の反復時間は次です。

```text
T = num_layers * (T_layer + 2 * (T_ar(n) + 0.02))
```

`T_layer` は、その TP 用の `a`、`b`、`alpha`、`beta`、`delta`、`epsilon` で計算した層の時間です。`q` と `p` はモデルではなく、ネットワークプロファイルとワーカー数の組に 1 組です。

当てはめは `analysis/fit_all_reduce.py` です。Vidur と同じく、`collective` が `all_reduce` で `num_workers` と `devices_per_node` が等しい行だけを使います。`fit` が `all` の行は全メッセージ、`size>=64KiB` は 64 KiB 未満を外した直線です。小さいメッセージは切片に支配されるので、運用域は後者を使います。

Random Forest も、TP が 2 以上のときだけ同じ行を学習します。入力は `size / (embedding_dim * 2)` で戻したトークン数、目的変数は `time_stats.all_reduce.median` です。pipeline parallel が 2 以上の send/recv は別ファイルで、このプログラムの対象外です。

`all_reduce.csv` は A100 と H100 の `*_dgx` と `*_pairwise_nvlink` にあります。A40 の network ディレクトリにはこのファイルが無く、all-reduce の係数は出せません。

A100 DGX、ワーカー 2、`size>=64KiB` では `q = 0.045` ミリ秒、`p = 6.1` マイクロ秒/MiB、当てはめ点の MAPE は 5.8% です。Llama-2-7B（`embedding_dim = 4096`）で `n = 512` ならメッセージは 4 MiB、`T_ar` は約 0.070 ミリ秒です。層数 32 で 2 回足すと、起動 0.02 ミリ秒を含めて反復あたり約 5.7 ミリ秒です。ワーカーを 8 にすると同じプロファイルの MAPE は 16.7% まで広がります。pairwise の 4 ワーカーは DGX より傾きが大きく、接続の名前まで係数のキーに含めます。

## 実行

リポジトリルートで実行します。出力先 `analysis_output/` は Git に含まれません。

```bash
python analysis/compare_mu_formula.py --output analysis_output/accuracy
python analysis/plot_mu_saturation.py --output analysis_output/curves
python analysis/fit_all_reduce.py --output analysis_output/network
python analysis/resolve_fit.py --device a100 --model meta-llama/Llama-2-7b-hf --tp 1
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
errors は、簡易式とプロファイルに記録された median の差です。Random Forest の予測値は入っていません。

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

`all` の decode は batch 1 付近の起動オーバーヘッドで MAPE が大きくなります。中央値 `median_ape_pct` も一緒に見てください。MAPE は絶対値なので、簡易式が短いか長いかは出ません。符号は次の節です。

A100、Llama-2-7B、TP=1、`operating` では、`composed_prefill` の `chunk>=512` が MAPE 2.5%（中央値 1.7%）、`composed_decode` の `batch>=32` が MAPE 9.5%（中央値 8.5%）です。全 69 プロファイルでは、prefill のこの行が MAPE 2〜9%（中央 3.3%）、decode が 3〜32%（中央 9.5%）です。A40 の大きいモデルで decode のずれが大きくなります。

## Random Forest との差

Vidur の Random Forest は、同じ median をオペレータごとに覚えます。GEMM はトークン数、prefill attention は `k` と `c^2`、decode attention は `B` と `k` です。格子の内側では実測にほぼ張り付くので、簡易式と Random Forest の差は、簡易式と合成した実測（GEMM をトークン数で補間し、attention の median を足したもの）の差とほぼ同じです。下の 69 組は合成実測との比較です。明示的に Random Forest を学習した 4 組では、batch 64 以上の符号付き差がこの合成実測と一致しました。

符号付き差は `(簡易式 − 比較対象) / 比較対象` です。負なら簡易式の方が短いです。

prefill は chunk 512 以上で、調べた 4 組（A100 の Llama-2-7B と 70B、H100 の 7B、A40 の 70B TP4）の中央値が +0.1% から +0.9% です。点の約半分が上、半分が下なので、`μ_prefill` は簡易式と Random Forest で揃います。

decode の batch 8 未満は、69 組中 62 組で簡易式の方が短く、うち 61 組は点の 90% 以上で短いです。`operating` の直線は `B >= 8` に当てるので、切片 `b + epsilon` が batch 1 の実測の床より下に出ます。A100、Llama-2-7B、TP=1 の 1 層では `b + epsilon = 0.16` ミリ秒です。`k = 512`、batch 1 の実測は 0.30 ミリ秒、式は 0.16 ミリ秒で、差は約 0.14 ミリ秒です。これは小さい batch の起動オーバーヘッドで、`B >= 8` の直線には乗っていません。batch 128 では同じ層の差が −0.03 ミリ秒（`k = 512`）と +0.06 ミリ秒（`k = 2048`）まで縮みます。小さい batch で簡易式の方が長い例外は、H100 の Qwen-72B TP8、internlm-20B TP4、Llama-2-7B の TP2 と TP4、phi-2、それに A100 の Llama-3-70B TP1 です。

decode の batch 64 以上では差は縮みますが、prefill のような 1% 以内には揃いません。69 組の符号付き中央値の絶対値は、半数の組で 6%、9 割の組で 12.5% までです。5% 以内は 25 組、10% 以内は 56 組です。残った符号は短い側が多く、−5% より短いのが 37 組、+5% より長いのが 7 組です。70B 級だから簡易式が長くなる、という並びにはなりません。batch 64 以上で、70B 級の符号付き中央値をデバイスと TP でまとめると次です。

| デバイス | TP 1–2 | TP 4–8 |
| --- | --- | --- |
| A100 | +6.5% | −4.6% |
| A40 | −9.9% | −14.5% |
| H100 | −4.6% | +0.8% |

簡易式が長くなるのは、主に A100 で TP が 1 か 2 の 70B 級です。A40 の Llama-2-70B は batch を大きくしても −12% から −25% のまま短いです。

## 曲線の出力

`python analysis/plot_mu_saturation.py` は `analysis_output/curves/` に次を書きます。

| ファイル | 内容 |
| --- | --- |
| `knee_summary.csv` | コンテキストごとの `t0_ms`、`t1_ms`、knee の batch、スループット天井、KV に入る件数 |
| `decode_curves.csv` | batch を振ったときの `mu_token_ms` とスループット |
| `prefill_curves.csv` | プロンプト長を振ったときの `mu_prefill_ms` |
| `plots/*.svg` | 上の曲線。decode の点はプロファイル実測、線は式 |

`memory_batch_cap` が 0 の行は、その TP では重みがデバイスメモリの 9 割に入りません。待ち行列はこの曲線には入っていません。

## `analysis_output/network` の読み方

`fit_all_reduce.py` は次の 2 ファイルを書きます。

| ファイル | 内容 |
| --- | --- |
| `all_reduce_coefficients.csv` | ネットワーク × ワーカー数 × `fit` の `q` と `p` |
| `all_reduce_errors.csv` | その直線を `all` と `size>=64KiB` に当てたときの誤差 |

| 列 | 意味 |
| --- | --- |
| `network` | `a100_dgx`、`h100_pairwise_nvlink` など、CSV のディレクトリ名 |
| `num_workers` | all-reduce に参加する GPU 数。TP に対応する |
| `fit` | 直線を当てた範囲。`all` または `size>=64KiB` |
| `q_ms` | 切片（ミリ秒） |
| `p_ms_per_byte` | メッセージ 1 バイトあたりの傾き（ミリ秒） |
| `p_ms_per_mebibyte` | 同じ傾きを MiB あたりにしたもの |
| `mape_pct` | 当てはめに使った点での絶対パーセント誤差の平均 |
| `median_ape_pct` | その中央値 |

`all_reduce_errors.csv` の `region` は、その直線をどの範囲で採点したかです。`fit` と `region` が違う行は、大きいメッセージに当てた直線を小さいメッセージに当てたときの誤差です。

### decode の図の読み方

decode の SVG は左右 2 枚です。左は `μ_token`、つまりその 1 反復の所要時間です。右は同じ直線から `B / μ_token * 1000` にしたスループットで、別の当てはめではありません。

横軸の decode batch は、1 回の反復に同時に載っている decode の件数です。目盛りの数値は軸の分割で、特別な batch サイズではありません。1 本の線は、載っている全リクエストの `k` が同じという仮定です。5 本は `k = 128, 512, 1024, 2048, 4096` です。`k = 128` の線上で batch が 102 の点は、コンテキスト 128 のリクエストが 102 件、同じ反復にいる状態です。`k = 128` の batch が 102 個ある、という意味ではありません。式が見るのはその反復に入ったリクエストだけで、待ち行列や別レプリカは入りません。

batch 128 以下の点は、その `k` に近い合成実測です。各線上の点がもう 1 つ、計算した knee です。実測は batch 128 までで、天井そのものは計測されていません。knee の batch が 128 を超える線は、最後の実測点より右に knee が来ます。

各線は自分の knee の 2.5 倍の batch で描画を止めます。そこでの遅延はどの `k` でも `3.5 * t0` です。右端の遅延が線どうしで揃って見えるのはこの描画範囲のためで、遅延の限界ではありません。A40、CodeLlama-34B、TP=1 では `t0` が 99.6 ミリ秒なので、右端は約 348 ミリ秒です。`k = 1024` の線は batch 約 272 で終わり、knee は 109、そこでの遅延は 199 ミリ秒、天井は 1094 トークン/秒です。描画端 272 の半分を knee と読むと約 135 になりますが、式の knee は 109 で、描画端の約 4 割の位置です。この TP=1 は重みが A40 の 9 割に乗らないので、メモリ上限の縦線はありません。 

## DES への引き当て

`analysis/resolve_fit.py` の `resolve(device, model, tp, network)` は、HW、モデル、TP、ネットワーク方式から係数を 1 組返します。計算は `coefficients.csv` の `operating`、通信は `all_reduce_coefficients.csv` の `size>=64KiB` です。TP=1 では通信項を 0 にし、`network` は使いません。`H` はモデルの `embedding_dim` で、選択項目ではありません。

この関数はスケジューラではありません。1 反復の処理時間に使う係数と、設計時に見る範囲を返します。反復ごとの `Ip`、`Id`、`Cj`、`B`、`Kp`、`Kd` は DES の状態から渡します。`contexts` の `context` は、その範囲を描くために固定した decode 側の平均 KV 長 `Kd` です。

### `Tbatch` の計算

`t_batch(resolved, Ip=..., Cj=..., Kp=..., Id=..., B=..., Kd=...)` は、`resolve` の戻り値で 1 反復の時間（ミリ秒）を返します。`t_batch_terms` は層あたりの内訳も返します。

```
n = Ip * Cj + Id * B
Tar(n) = q + p * (2 * H * n)
Tbatch = L * [a*n + b + Ip*{α*Cj*(Cj+Kp)+δ} + Id*{β*B*Kd+ε} + 2*(Tar(n)+t_launch)]
```

`Ip` と `Id` は、その反復に Prefill または Decode があるとき 1、無いとき 0 です。TP=1 では `q`、`p`、`t_launch` は 0 です。`analysis/t_batch.ipynb` が H100、Llama-2-7B、TP=2、`h100_dgx` で、decode だけ、prefill だけ、混合の 3 通りを計算します。


### `batch_high` とチャンク

`contexts` の各行は `Kd` を 128、512、1024、2048、4096 に固定したときの目安です。

`knee_batch` が decode だけの knee です。`t0 / t1` で、スループットが天井の半分になる batch です。`t0` は `L * (b + ε)` です。TP が 2 以上では、通信の切片と起動 0.02 ミリ秒を層あたり 2 回足します。曲線 CSV の `t0_ms` は実測反復に合わせた別の切片なので、ここの knee より大きくなります。

`batch_high` は knee そのものではありません。`min(knee_batch, kv_batch_cap, 128)` です。128 はプロファイルした decode batch の上限です。`batch_binding` が、その三つのうちどれが上限になったかを示します。`knee` のときは `batch_high` が knee と一致し、`memory` のときは KV が先に埋まり、`profiled` のときは実測の 128 が先に来ます。`batch_low` は、`batch_high` が 8 以上なら 8、それ未満で 1 件は載るなら 1 です。8 は operating の当てはめに使った decode batch の下限です。

`chunk_size` は 512 に固定していません。128、256、512、1024 のうち、`B = batch_high` かつ `Kp = 0` の混合反復が、同じ `B` の decode だけの反復の 2 倍以内に収まる最大値です。どれも超えるときは 128 を返し、`chunk_within_2x` が偽になります。この値は Sarathi の `Cmax` の候補です。その反復の prefill 長 `Cj` ではありません。判定は `Cj + B <= Cmax` を課さず、候補の `Cj` を `batch_high` に足した処理時間だけを見ています。

Sarathi で DES を動かすときは、`Cmax` を設定として持ち、反復ごとに prefill へ回すトークンを `B` から逆算します。

```text
Cj = min(残りの入力, Cmax - B)
```

`B` が小さいときは `Cj` が `Cmax` 近くまで広がり、`B` が `Cmax` 以上ならその反復の prefill は 0 です。ツールの `chunk_size` を `Cmax` に採用しても、Sarathi の既定 512 を採用しても、式に渡すのはこの `Cj` と、その反復の `B`、`Kp`、`Kd` です。

### 出力のうち DES に渡すもの

反復時間の計算に使います。プロファイルを選んだときに 1 回引き、リクエストのたびに引き直すものではありません。

| フィールド | 役割 |
| --- | --- |
| `coefficients` の `a_ms_per_token`、`b_ms`、`alpha`、`delta_ms`、`beta`、`epsilon_ms` | 層の計算時間 |
| `q_ms`、`p_ms_per_byte`、`launch_ms` | TP が 2 以上の all-reduce。TP=1 では 0 |
| `hidden` | 通信バイト数に使う `H` |
| `num_layers` | 層数 `L`。層時間に掛ける |
| `device`、`model`、`tp`、`network` | 上の係数を一意に引くキー |

実行中に DES が自分で更新し、同じ式へ渡すものは出力にありません。`Ip`、`Id`、`Cj`、`B`、`Kp`、その反復の decode リクエストの平均 `Kd` です。

### スケジューラの制約に使えるもの

処理時間の式には入りません。受付や同時実行数の上限にするなら、DES のスケジューラ側で使います。

| フィールド | 役割 |
| --- | --- |
| `weights_fit` | 偽なら重みがデバイスメモリの 9 割に載らず、その構成では起動しない |
| `kv_token_budget` | 重みを除いたあとに KV へ使えるトークン数 |
| `kv_batch_cap` | その `Kd` を全リクエストが占有するときの同時件数 `kv_token_budget / Kd` |
| `batch_low`、`batch_high`、`batch_binding` | 推奨する decode 件数の範囲と、上限の理由。式は範囲外の `B` でも計算できる |

### 設計時の確認だけで、イベントループには渡さないもの

係数からいつでも再計算できます。Sarathi の `Cmax` を 512 など別の値にするなら、チャンクの 3 列は使いません。

| フィールド | 役割 |
| --- | --- |
| `t0_ms`、`t1_ms` | decode だけの直線 `t0 + t1 * B` |
| `knee_batch` | その直線の knee。`batch_high` より大きいことがある |
| `throughput_ceiling_tok_s` | 天井 `1000 / t1`（トークン/秒） |
| `chunk_size` | `Cmax` の候補。反復ごとの `Cj` ではない |
| `chunk_over_decode`、`chunk_within_2x` | その候補を `batch_high` に足した混合反復が、decode だけの反復の何倍か |
| `contexts[].context` | 上の列を出したサンプルの `Kd`。実行中の `Kd` はリクエスト状態の平均 |

### 出力から設計範囲を決める

`contexts` は 5 本のサンプルです。設計で使うのは、想定する平均 `Kd` に一番近い 1 行です。`Kd` が 1024 前後なら `context` が 1024 の行だけを見ます。ほかの行は、コンテキストが伸びたときの上限がどれだけ下がるかを見るためのものです。

H100、Llama-2-7B、TP=2、`h100_dgx`、`Kd = 1024` では次です。`batch_low` は 8、`batch_high` は 70.7、`batch_binding` は `knee`、`kv_batch_cap` は 263、`chunk_size` は 512、`chunk_within_2x` は真です。

- 同時にメモリへ置く件数は 263 以下にします。`kv_token_budget` の 270208 は、重みを除いた KV の総トークン数で、`263 = 270208 / 1024` です。
- スケジューラが 1 反復に載せる decode 件数 `B` は 8 以上 70 以下にします。70.7 は knee で、この行では KV の 263 より先に knee が来ています。
- `Cmax` は 512 にします。Sarathi は反復ごとに `Cj = min(残りの入力, 512 - B)` とします。`B` が 70 のとき prefill へ残る枠は 442 トークンです。
- その点は knee なので、decode 反復は `2 * t0` です。`t0` は 6.60 ミリ秒、反復は 13.2 ミリ秒です。天井 10711 トークン/秒は `B` を無限に増やした極限で、knee のスループットはその半分の約 5350 トークン/秒です。

`context` が 128 の行は `knee_batch` が 299、`kv_batch_cap` が 2111 でも、`batch_high` は 128 です。`batch_binding` が `profiled` で、実測が batch 128 までしかないためです。この行で `B` を 299 まで取る根拠はありません。

`chunk_over_decode` は、`Cj` を縮めずに候補のチャンクを `batch_high` へ足したときの倍率です。1.57 かつ `chunk_within_2x` が真なら、その `chunk_size` を `Cmax` にしてよい、という判定です。Sarathi が `Cj` を `Cmax - B` まで縮めると、実際の混合反復はこの倍率より短くなります。

`device` と `network` は同じ装置の通信プロファイルにします。H100 の計算係数に `a100_dgx` の `q` と `p` を渡すと、通信だけ別の装置になり、`t0` と `batch_high` がずれます。H100 の TP=2 は `h100_dgx` または `h100_pairwise_nvlink` です。

```bash
python analysis/resolve_fit.py --list
a100   Qwen/Qwen-72B                                1 -
a100   Qwen/Qwen-72B                                2 a100_dgx
a100   Qwen/Qwen-72B                                2 a100_pairwise_nvlink
a100   Qwen/Qwen-72B                                4 a100_dgx
a100   Qwen/Qwen-72B                                4 a100_pairwise_nvlink
a100   Qwen/Qwen-72B                                8 a100_dgx
a100   codellama/CodeLlama-34b-Instruct-hf          1 -
a100   codellama/CodeLlama-34b-Instruct-hf          2 a100_dgx
a100   codellama/CodeLlama-34b-Instruct-hf          2 a100_pairwise_nvlink
a100   codellama/CodeLlama-34b-Instruct-hf          4 a100_dgx
a100   codellama/CodeLlama-34b-Instruct-hf          4 a100_pairwise_nvlink
a100   codellama/CodeLlama-34b-Instruct-hf          8 a100_dgx
a100   internlm/internlm-20b                        1 -
a100   internlm/internlm-20b                        2 a100_dgx
a100   internlm/internlm-20b                        2 a100_pairwise_nvlink
a100   internlm/internlm-20b                        4 a100_dgx
a100   internlm/internlm-20b                        4 a100_pairwise_nvlink
a100   internlm/internlm-20b                        8 a100_dgx
a100   meta-llama/Llama-2-70b-hf                    1 -
a100   meta-llama/Llama-2-70b-hf                    2 a100_dgx
a100   meta-llama/Llama-2-70b-hf                    2 a100_pairwise_nvlink
a100   meta-llama/Llama-2-70b-hf                    4 a100_dgx
a100   meta-llama/Llama-2-70b-hf                    4 a100_pairwise_nvlink
a100   meta-llama/Llama-2-70b-hf                    8 a100_dgx
a100   meta-llama/Llama-2-7b-hf                     1 -
a100   meta-llama/Llama-2-7b-hf                     2 a100_dgx
a100   meta-llama/Llama-2-7b-hf                     2 a100_pairwise_nvlink
a100   meta-llama/Llama-2-7b-hf                     4 a100_dgx
a100   meta-llama/Llama-2-7b-hf                     4 a100_pairwise_nvlink
a100   meta-llama/Llama-2-7b-hf                     8 a100_dgx
a100   meta-llama/Meta-Llama-3-70B                  1 -
a100   meta-llama/Meta-Llama-3-70B                  2 a100_dgx
a100   meta-llama/Meta-Llama-3-70B                  2 a100_pairwise_nvlink
a100   meta-llama/Meta-Llama-3-70B                  4 a100_dgx
a100   meta-llama/Meta-Llama-3-70B                  4 a100_pairwise_nvlink
a100   meta-llama/Meta-Llama-3-70B                  8 a100_dgx
a100   meta-llama/Meta-Llama-3-8B                   1 -
a100   meta-llama/Meta-Llama-3-8B                   4 a100_dgx
a100   meta-llama/Meta-Llama-3-8B                   4 a100_pairwise_nvlink
a100   microsoft/phi-2                              1 -
a40    Qwen/Qwen-72B                                1 -
a40    codellama/CodeLlama-34b-Instruct-hf          1 -
a40    internlm/internlm-20b                        1 -
a40    meta-llama/Llama-2-70b-hf                    1 -
a40    meta-llama/Llama-2-7b-hf                     1 -
a40    microsoft/phi-2                              1 -
h100   Qwen/Qwen-72B                                1 -
h100   Qwen/Qwen-72B                                2 h100_dgx
h100   Qwen/Qwen-72B                                2 h100_pairwise_nvlink
h100   Qwen/Qwen-72B                                4 h100_dgx
h100   Qwen/Qwen-72B                                4 h100_pairwise_nvlink
h100   Qwen/Qwen-72B                                8 h100_dgx
h100   codellama/CodeLlama-34b-Instruct-hf          1 -
h100   codellama/CodeLlama-34b-Instruct-hf          2 h100_dgx
h100   codellama/CodeLlama-34b-Instruct-hf          2 h100_pairwise_nvlink
h100   codellama/CodeLlama-34b-Instruct-hf          4 h100_dgx
h100   codellama/CodeLlama-34b-Instruct-hf          4 h100_pairwise_nvlink
h100   codellama/CodeLlama-34b-Instruct-hf          8 h100_dgx
h100   internlm/internlm-20b                        1 -
h100   internlm/internlm-20b                        2 h100_dgx
h100   internlm/internlm-20b                        2 h100_pairwise_nvlink
h100   internlm/internlm-20b                        4 h100_dgx
h100   internlm/internlm-20b                        4 h100_pairwise_nvlink
h100   internlm/internlm-20b                        8 h100_dgx
h100   meta-llama/Llama-2-70b-hf                    1 -
h100   meta-llama/Llama-2-70b-hf                    2 h100_dgx
h100   meta-llama/Llama-2-70b-hf                    2 h100_pairwise_nvlink
h100   meta-llama/Llama-2-70b-hf                    4 h100_dgx
h100   meta-llama/Llama-2-70b-hf                    4 h100_pairwise_nvlink
h100   meta-llama/Llama-2-70b-hf                    8 h100_dgx
h100   meta-llama/Llama-2-7b-hf                     1 -
h100   meta-llama/Llama-2-7b-hf                     2 h100_dgx
h100   meta-llama/Llama-2-7b-hf                     2 h100_pairwise_nvlink
h100   meta-llama/Llama-2-7b-hf                     4 h100_dgx
h100   meta-llama/Llama-2-7b-hf                     4 h100_pairwise_nvlink
h100   meta-llama/Llama-2-7b-hf                     8 h100_dgx
h100   microsoft/phi-2                              1 -
77 configurations
```
```bash
python analysis/resolve_fit.py --device a100 --model meta-llama/Llama-2-7b-hf --tp 2 --network a100_dgx
{
  "device": "h100",
  "model": "meta-llama/Llama-2-7b-hf",
  "tp": 2,
  "network": "a100_dgx",
  "hidden": 4096,
  "num_layers": 32,
  "communicate": true,
  "kv_token_budget": 270208,
  "weights_fit": true,
  "coefficients": {
    "a_ms_per_token": 0.00031863335539535016,
    "b_ms": 0.08484676856343036,
    "alpha": 5.211844172611951e-08,
    "delta_ms": 0.030253100568336536,
    "beta": 2.4856855242698035e-06,
    "epsilon_ms": 0.03341779181587644,
    "q_ms": 0.045445052641215664,
    "p_ms_per_byte": 5.8234558696764595e-09,
    "launch_ms": 0.02
  },
  "contexts": [
    {
      "context": 128,
      "t0_ms": 7.97294930117562,
      "t1_ms": 0.023430803311061253,
      "knee_batch": 340.27639579099434,
      "throughput_ceiling_tok_s": 42678.86110110097,
      "kv_batch_cap": 2111,
      "batch_low": 8,
      "batch_high": 128.0,
      "batch_binding": "profiled",
      "chunk_size": 512,
      "chunk_over_decode": 1.7463491218247766,
      "chunk_within_2x": true
    },
    {
      "context": 512,
      "t0_ms": 7.97294930117562,
      "t1_ms": 0.0539749070332886,
      "knee_batch": 147.7158505573408,
      "throughput_ceiling_tok_s": 18527.127788904905,
      "kv_batch_cap": 527,
      "batch_low": 8,
      "batch_high": 128.0,
      "batch_binding": "profiled",
      "chunk_size": 512,
      "chunk_over_decode": 1.5502725321088804,
      "chunk_within_2x": true
    },
    {
      "context": 1024,
      "t0_ms": 7.97294930117562,
      "t1_ms": 0.09470037866292506,
      "knee_batch": 84.19131384420756,
      "throughput_ceiling_tok_s": 10559.619867618303,
      "kv_batch_cap": 263,
      "batch_low": 8,
      "batch_high": 84.19131384420756,
      "batch_binding": "knee",
      "chunk_size": 512,
      "chunk_over_decode": 1.5135496923867584,
      "chunk_within_2x": true
    },
    {
      "context": 2048,
      "t0_ms": 7.97294930117562,
      "t1_ms": 0.17615132192219796,
      "knee_batch": 45.261932832369496,
      "throughput_ceiling_tok_s": 5676.937244000232,
      "kv_batch_cap": 131,
      "batch_low": 8,
      "batch_high": 45.261932832369496,
      "batch_binding": "knee",
      "chunk_size": 512,
      "chunk_over_decode": 1.5135496923867588,
      "chunk_within_2x": true
    },
    {
      "context": 4096,
      "t0_ms": 7.97294930117562,
      "t1_ms": 0.3390532084407438,
      "knee_batch": 23.515333589798633,
      "throughput_ceiling_tok_s": 2949.3895798799663,
      "kv_batch_cap": 65,
      "batch_low": 8,
      "batch_high": 23.515333589798633,
      "batch_binding": "knee",
      "chunk_size": 512,
      "chunk_over_decode": 1.5135496923867586,
      "chunk_within_2x": true
    }
  ]
}
```

## 制限事項

`python analysis/resolve_fit.py --list` が返す 77 件は、反復時間の係数が揃っている組み合わせの数です。`device`、`model`、TP、ネットワーク方式の組で、計算係数（`operating`）があり、TP が 2 以上のときは同じ装置の all-reduce 係数もあるものです。この 77 件について DES の処理時間は計算できます。77 件すべてを、実測のエンドツーエンド性能と照合できる構成、という意味ではありません。

A40 の TP が 2 以上は all-reduce の実測が無いので、77 件に入っていません。

77 件のうち 8 件は、重みがデバイスメモリの 9 割に載らず、`weights_fit` が偽です。係数は出ますが、その構成では起動できません。

- A100、TP=1: Qwen-72B、Llama-2-70B、Llama-3-70B
- H100、TP=1: Qwen-72B、Llama-2-70B
- A40、TP=1: Qwen-72B、CodeLlama-34B、Llama-2-70B

残る 69 件が、メモリに載る前提で DES に渡せる構成です。照合できるのは、プロファイルに記録された median と簡易式の反復時間です。待ち行列まで含めたシステム全体の実測は、この 77 件には含まれていません。各構成の `B` は、想定する `Kd` の行の `batch_low` から `batch_high` までを使います。
