# Versions of how the arm follows the hand / 手臂跟随版本对照

Chosen in the window with the button at the bottom right or key `A`, only while the arm waits at its start. Every round in `hand-*.jsonl` (`kind: trial`) says which one was used (`tracking`). A name is never given to something else once participants have used it; a change gets the next number.

在窗口右下角的按钮（或按 `A`）切换，只有机械臂停在起始位时能换。每一轮的日志都记着用的是哪个版本（`tracking`）。版本名一旦给参与者用过，内容就不再改；再改就叫 V3。

| | V1 Normal | V2 Lift help |
|---|---|---|
| Based on / 基于 | `a399fb4` (24 Dec 22:53) = the lab version; its arm following is that of `15ccebf`, 3 of 3 rounds in the bowl at 22:30 | V1 |
| Difference / 区别 | none / 无 | Only with a fist that closed at the table and was lifted 3 cm: 1. the palm keeps the height it reached (24 cm at most) until the hand is open; 2. it comes in to 33.5 cm from the base (V1: up to 36 cm). / 只在抓起东西之后：1. 高度不会自己往下掉，张开手才放下；2. 自动往里收到 33.5 cm 以内 |
| Why / 原因 | | In V1 the hand sank on the way to the bowl, and at 36 cm the arm could not rise: it scraped along the bowl. / V1 搬运时会往下掉，伸到头时抬不起来，会刮碗 |
| Tried on the arm / 上过真机 | yes / 是 | **no, only replays / 没有，只做过回放** |
| Default / 默认 | yes / 是 | no / 否 |

Window, tutorial, limits and stops are the same in both. / 界面、教程、限位和急停两版完全相同。

Code / 代码: `VERSIONS` in `teleop/guide.py`, class `Carry` in `teleop/hand_follow.py`.
