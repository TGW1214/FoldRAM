# When should FoldRAM retrain a dictionary?

This experiment adds two opt-in policies to the FRX writer. Both keep the existing file format and 4 KiB random access. The root application on this branch still uses the mainline code. Run the experiment from **research/vocabulary**.

語彙の変化と実際の符号化サイズから、辞書を学習し直す価値があるかを判定します。既定値・FRX形式・復元処理は維持しています。[日本語の実測報告](Report.ja.md) と [再現手順](Reproduce.md) を参照してください。

## Choosing a policy

* **vocab-exact** skips training when the ordered training pages match the previous successful trial in the same environment. Duplicate references and a partial last page can change while that training input stays the same. The writer still encodes and prices the current records. This is the better starting point if matching the ordinary learner matters.
* **vocab** additionally compares frequently repeated 16-byte fragments sampled every 64 bytes. If the vocabulary matches, it tries the old dictionary on the entire group. The result must beat the current ABCD candidate and stay within 1/512 of the previous winning cost on the high side. It periodically retrains to check missed savings. This comparison cannot bound the size of a hypothetical newly trained result.

The implementation starts in [foldvocab.py](FoldRAM/foldvocab.py). See [the tests](FoldRAM/test_vocab.py) for drift, tails, duplicates, damaged profiles and the audit interval. Use a separate local history for each trusted series. The dictionary cache can contain fragments of the original input. Keep it out of Git. Readers do not need any history files.

## Run it

Use 64-bit CPython 3.14 with the standard compression.zstd module and Tk for the desktop option tests. The local FoldRAM2.pyw is a test fixture for those options. Run this experiment through the CLI or Python, since the separate Query and server components of that fixture are omitted. From this directory on Windows, verify the published records and run the tests.

```powershell
python.exe -I -B -X utf8 verify.py
Push-Location FoldRAM
python.exe -B -W error -X utf8 -m unittest discover -v
Pop-Location
```

For a new output path and an existing local input, run the following command. Use the same history and series on subsequent related inputs, with a new output name each time.

```powershell
python.exe -B FoldRAM/foldfast.py build input.bin first.frx --workers 1 --adaptive abcd-learn --history FoldRAM-learning.json --series example --reuse vocab-exact
python.exe -B FoldRAM/foldfast.py verify first.frx
```

## Measured trade-offs

One worker on a Core i7-14700F, Windows 11, CPython 3.14.6, Zstandard 1.5.7. Synthetic records only. The reference is the ordinary abcd-learn writer without a series. The two batches use different seeds and workloads.

|Batch and policy|Build time (s)|CPU time (s)|Training calls|Total FRX bytes|
|---|---:|---:|---:|---:|
|36 changed inputs · ordinary|9.666|8.313|36|6,398,646|
|36 · vocab|8.441|7.781|26|6,392,860|
|36 · vocab-exact|11.119|8.781|30|6,398,646|
|18 additional inputs · ordinary|5.754|4.773|18|3,086,348|
|18 · vocab|4.610|3.797|8|3,086,960|
|18 · vocab-exact|5.174|4.313|12|3,086,348|

The first batch had a median peak working set of 48.18 MiB for the ordinary learner and 48.05 MiB for vocab. These peaks include the Python process and earlier verification work. **No material RAM reduction was demonstrated.** Timings varied across repeats. The first batch used medians of three totals, the second used sums of four-run per-input medians with balanced order.

The heuristic saved 5,786 bytes in the first batch and added 612 bytes in the second. It can increase individual file sizes. In a separate chronological trial, nine updates saved 173 FRX bytes, but the final state grew by 3,752 bytes. Keep the extra local state in the storage budget. The exact policy matched the ordinary learner byte-for-byte on all 54 changed inputs tested. These observations are specific to the training conditions and workload.

## Reproduce the benchmarks

```powershell
python.exe -I -B -X utf8 prepare_comparison.py fresh-study
Push-Location fresh-study
python.exe -I -B -X utf8 benchmark.py --out fresh
python.exe -I -B -X utf8 summarize.py fresh fresh-summary
python.exe -I -B -X utf8 multigroup.py --root FoldRAM --old previous --out fresh-stream.json
python.exe -I -B -X utf8 crossover.py fresh-cross.json
Pop-Location
```

Choose a new study directory each time. The preparation script combines shared modules with the [baseline](baseline/) and [previous reader](previous/) overrides. Original measurements are in [proof](proof/), including [per-case results](proof/Cases.csv) and [aggregate results](proof/Results.csv). The original manifests also name four unrelated Matrix, Query and server modules. Those files are excluded from this FRX distribution and explicitly listed by the verifier. All benchmark scripts and included encoder and reader modules retain their original measured bytes.
