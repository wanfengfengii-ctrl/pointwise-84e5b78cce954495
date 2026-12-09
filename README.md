# loadwire

两拍四路、等长小端 i16 字节流的抗丢槽传输库。首拍只拿到 `a`、`b`，检查通过后
才拿到 `c`、`d`；每个槽是一帧自描述、带 CRC 的数据。仅依赖 Python 标准库，
全部状态都在进程内存中。

## 运行入口

- 验证（实核，失败非零退出）：`python3 -I tests/test_loadwire.py`
- 演示：`python3 -I demo/demo.py`
- 独立造槽工具自检：`python3 -I tools/make_slot.py selftest`

## 公共 API

```python
from loadwire import Encoder, Receiver

enc = Encoder()
enc.first(a, b, emit)          # 发槽 0..2（首拍）
# 首拍检查通过后
enc.last(c, d, emit)           # 发槽 3..6（末拍）

def deliver(name: str, chunks): ...   # 每路最多调用一次，同步读尽
recv = Receiver(n, deliver)
recv.slot(i, chunks)           # 按序 0..6 各调用一次（含空/坏槽）
recv.cut()                     # 首拍收完
verdict = recv.finish()        # 末拍收完 -> "accepted" / "incomplete"
# finish 后同一实例可在同 n 下接下一班
```

- `emit(i, chunks)` / `deliver(name, chunks)` 都是同步调用，调用方负责把
  `chunks` 迭代器读尽；每个分片是 `bytes`，且不超过 32 KiB。
- `n` 为偶数，范围 `2..1048576` 字节；四路等长，载荷按原样字节透传，库不解释
  i16 含义（演示脚本才做 i16 解包）。
- 槽必须按索引顺序、每索引恰好调用一次；乱序或重复调用抛 `RuntimeError`。

## 槽帧格式

所有帧字段为大端，载荷本身（小端 i16 字节）原样不变：

```
偏移  字段        长度  说明
0     magic       u32   0x4C574952 ("LWIR")
4     ver         u8    1
5     slot        u8    全局槽号 0..6
6     kind        u8    0=原始路, 1=XOR 校验, 2=GF(256) 校验
7     rsv         u8    0
8     n           u32   路长 n（偶数，2..1048576），载荷长度也恒为 n
12    payload     n     原样载荷
12+n  crc         u32   zlib.crc32，覆盖前面全部字节
```

整帧长度 `n + 16`，满足“槽长 ≤ n + 32”。

### 纠删码布局

首拍（3 槽，容忍 1 槽坏失）：

| 槽 | kind | 内容 |
|----|------|------|
| 0 | raw | `a` |
| 1 | raw | `b` |
| 2 | xor | `a XOR b` |

末拍（4 槽，容忍 2 槽坏失），GF(2^8) 模数 `0x11D`：

| 槽 | kind | 内容 |
|----|------|------|
| 3 | raw | `c` |
| 4 | raw | `d` |
| 5 | xor | `c XOR d` |
| 6 | gf256 | `c XOR gf256_mul(2, d)` |

末拍 2×4 系数矩阵 `[[1,0],[0,1],[1,1],[1,2]]` 的任意两列在 GF(256) 上都线性
无关，因此任意两槽即可解出 `c`、`d`。

## 坏失与交付规则

空槽、坏标识（magic/ver/kind/slot 不符）、长度字段错、截断、CRC 错、尾随字节
都计为**一槽坏失**。

- `cut()`：首拍坏失 ≤ 1 且可解时，按 `a`、`b` 顺序交付原样字节；否则不交付，
  存活首拍载荷保留到 `finish()` 兜底。
- `finish()`：两拍合计坏失 ≤ 2 且两拍都仍可解（每拍至少 2 个存活槽）时返回
  `accepted`，按 `a`、`b`、`c`、`d` 顺序补交此前未交的路；否则返回
  `incomplete`，且不追加任何交付。
- 每路最多交付一次。`finish()` 后实例自动复位，可接同 n 的下一班。

信息论边界：首拍 3 槽只带 2 路数据，若首拍坏 2 槽则数学上无法恢复两路，
此时即使总坏失 ≤ 2 也判 `incomplete`（库在 `finish()` 中显式检查可解性）。

## 内存

接收端复用单个帧缓冲，恢复器只在固定数量的 32 KiB 暂存块上工作，交付即释放。
四路各 1 MiB、首拍丢两槽且末拍丢两槽的场景下，`tracemalloc` 实测峰值增量约
5.0 MiB；干净班次约 7.2 MiB，均 ≤ 8 MiB（备料数据作为基线，不计入增量）。
不使用临时文件、socket 或任何进程外存储。

## 独立造槽样例

`tools/make_slot.py` 不导入本包即可按相同格式造槽（标准库自包含）：

```
python3 tools/make_slot.py raw    SLOT N INFILE OUTFILE
python3 tools/make_slot.py xor    SLOT N INFILE1 INFILE2 OUTFILE
python3 tools/make_slot.py gf256  SLOT N INFILE_C INFILE_D OUTFILE
python3 tools/make_slot.py selftest
```

## 目录

```
loadwire/          库（gf.py 为 GF(256) 运算，codec.py 为协议实现）
tools/make_slot.py 独立造槽样例
tests/             unittest 验证（协议、恢复、坏帧、复用、内存）
demo/demo.py       受控拒绝 + 实收数据峰峰值演示
```
