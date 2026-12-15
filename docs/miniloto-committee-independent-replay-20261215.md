# 旧Committee：1395回の再実行と直近300回

ユーザー指摘を受け、保存済みの5個一致を単に引用せず、既存 `generate_miniloto_model_ranks.py` と `audit_miniloto_assembly_vnext_fixed.py` の旧Committee部分を分離したPython/NumPyコードとして実行した。固定版は A1統計得点＋0.15×4core共起得点、cap2→3→4、Pair最大2・Triple最大1の原則。詳細は `scripts/committee_1395_isolated_replay.py` と `scripts/committee_last300_isolated.py`。既存ファイルは変更していない。

第1395回、同回より前の情報から生成された候補の第7口が `20 25 26 27 31` で、当選本数字5個と一致した。対象回以降の全本数字・ボーナスを書き換えても10口が変わらないテスト `scripts/test_committee_1395_isolated.py` はPASS。なお過去文書には旧Committeeの第6口とする記録もある。今回再実行したcap2→3→4固定版では第7口であり、構成・順序の違いは未解決。第6口として再現したとは主張しない。

その固定版で、第1117〜1416回の各10口を生成し保存してから別スクリプトで照合。300回で3+71回、4+4回（5を含む）、5個一致1回（1395）。数字捕捉1219/1500、Pair645/3000、Triple97/3000。1200〜1399の200回に限ると41/3/1で、既存 `data/miniloto-assembly-vnext-fixed-audit.json` の旧Committee基準欄と一致。

`research/committee-isolated-last300-predictions.json` が300回各10口、`research/committee-isolated-last300-evaluation.json` が結果。後日の再計算であり実際に抽せん前に作成・購入した証拠ではない。また1395の成功を知りながら旧Committeeを選択したため、300回の成績は独立な選択後の将来検証ではない。元の1409優先モデルとは別方式。ユーザー希望の300回中5個一致3回は未達。