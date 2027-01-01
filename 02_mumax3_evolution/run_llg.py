# -*- coding: utf-8 -*-
"""用带阻尼的 Landau–Lifshitz–Gilbert 时间积分生成 LTEM 全流程。

材料、网格、成像和输出文件与 run_detailed.py 相同。
Mumax 不调用 relax()，而是在 alpha 为表中阻尼时积分 1.2 ns。
结果写到 datasets/Benchmark/llg，不覆盖 relax 的结果。一次只算一个样品。
"""

from __future__ import annotations

import run_detailed as flow

flow.SOLVER = "llg"


if __name__ == "__main__":
    raise SystemExit(flow.main())
