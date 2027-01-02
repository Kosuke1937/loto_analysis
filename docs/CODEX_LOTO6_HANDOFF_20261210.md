# ロト6 Codex引き継ぎ（2026-12-10）

## 対象と現状
- Repository: `Kosuke1937/loto_analysis`
- 最終履歴（作業開始時点のmain）: 第2159回、2026-11-30、24・32・33・34・36・40、ボーナス43。
- 第2160回（2026-12-03）: `data/loto6-2160-reconstructed-blind.json` に結果参照前の事後再現候補10口が保存されている。当選結果はmainの履歴に未登録で、`data/loto6-result-audit-2160-status.json` はPENDING。
- 第2158回（2026-11-26）: `data/loto6-forecast-2158-predraw.json` が本来の抽せん前固定予測。結果は05・13・15・23・27・42、B16、最大2個一致、正解ペア2/15、Triple0/20。
- 第2159回（2026-11-30）: `data/loto6-2159-reconstructed-blind.json` は第2158回までで後から再計算。結果は最大2個一致、正解ペア1/15、Triple0/20。
- 研究方式: ロト6の分散10口 v3 を比較基準とし、ミニロト第1409回の構成思想を移したMain6 + Core2 + Flow×Band1 + Tail/Rare1を研究。歴史上500回の「4個以上」改善9→13例は探索的で、独立した証拠ではない。

## 本PRの変更
- `scripts/audit_loto6_forecast.py`: 過去10口を読み取り、43数字の範囲/ユニーク性とcutoffを検証。既存のhistory JSを唯一のローカル結果入力とする。
- 結果あり: 各口の本数字一致数・ボーナス判定・等級・最大一致、正解数字/pair/triple/4core/5coreを計算。
- 従来分散型10口が保存されていれば、同じ当選結果でpaired differenceを計算。
- 結果なし: `PENDING_RESULT` にし、仮想の不的中やゼロ円を登録しない。
- 出力先 `--output` は新規作成専用。保存済み元データは書き換えない。
- `tests/test_loto6_audit.py`: 第2158回の固定10口による回帰テスト、賞区分、記録未取得、JS履歴重複、同一口数、事後再現ラベルなどを検証。
- `AGENTS.md`: Codexによる将来の実装ルールを明文化。

## ローカル検証
```bash
python -m unittest discover -s tests -v
python scripts/audit_loto6_forecast.py --forecast data/loto6-forecast-2158-predraw.json
python scripts/audit_loto6_forecast.py --forecast data/loto6-2160-reconstructed-blind.json
```

上2つの結果は「最大2個、正解ペア2組」と「結果未取得によるPENDING」を返すことを確認する。第2160回のデータ更新が後日行われた場合、後者は新たな監査結果を返す。

## Codexへの次タスク（優先順）
1. **履歴データ取込を堅牢化**：第2160回以降の公式結果を外部確認して導入する。ただし入力元、確認日時、抽せん後か否かを保存。第三者サイトと公式サイトの不一致は `conflict` にして自動採用しない。
2. **自動監査とCI**：GitHub Actionsでテストを回し、history更新後に保存済み予測を再監査。ソースと異なる値は上書きせず監査エラーを出す。
3. **研究比較の再現**：第2158回のMain6+4のパラメータ・seed・計算手順を独立モジュール化。第2158回の10口完全再現を「チェックサム」として保持。
4. **厳密被覆計算**：任意の10口に対する3個以上一致の全 `6,096,454` 通り厳密検証（4個以上・5個以上は必要なら組合せ式で効率化）。
5. **検証計画**：事前固定・過去再生を別系列に集計。実購入の明示確認がないものを収支へ反映しない。10口固定・同時点・同一予算のpaired比較と信頼区間をレポートする。

## 受入基準
- `python -m unittest discover -s tests -v` が成功し、保存済み第2158回を最大2個・Pair2・Triple0として照合できる。
- 第2160回に結果が存在しない場合はPENDING（不的中ではない）を返す。
- 第2158回予測元ファイル、研究履歴、購入実績のいずれも変更しない。
- 公平抽せん下の数学的確率と過去検証での経験的な的中率を混同しない。
