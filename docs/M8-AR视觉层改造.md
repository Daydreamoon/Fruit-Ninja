# M8 · AR 视觉层改造（食指刀刃 / 五指轮廓 / 透明人物）

需求原话（m02482）：

> 我希望识别我的食指来切水果，并且要把我五个手指的轮廓显示出来，然后透明我的人物在背景里

参考效果来自 B 站视频《python手势识别切水果游戏》（BV1sK411m76k）：摄像头画面当背景，人像半透明化，骨架上屏，指尖当刀。

这一版把 M0~M7 的"姿态 + 掌心取刀 + 黑背景 + 右下角小预览"整体换掉。

---

## 1. 换了哪些模型

| 用途 | 旧（M2~M7） | 新（M8） | CPU 耗时 |
|---|---|---|---|
| 手部 | Pose Landmarker lite（33 点全身） | **Hand Landmarker**（每手 21 点） | 8.8 ms |
| 人像 | 无 | **Selfie Segmenter**（320×180 人像掩码） | 6.3 ms |

两个模型都在 `models/`，首次运行由 `vision/models.py:ensure_model()` 自动下载：

- `hand_landmarker.task` · 7.5 MB · `.../hand_landmarker/float16/1/hand_landmarker.task`
- `selfie_segmenter.tflite` · 244 KB · `.../image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite`

两模型共用同一个递增 timestamp 顺序执行，合计 `infer_ms ≈ 17~23 ms`（含预处理），在 16.6 fps 的帧间隔（60 ms）里仍有余量。

**为什么不用姿态模型继续算**：姿态模型给的是身体 33 点，手上只有手腕和食指/小指根，指尖要靠估算；换成 Hand Landmarker 后食指指尖是直接回归出来的 8 号点，五个手指各有 4 个点，才画得出"五指轮廓"。

**分割输入为什么是 320×180**：1280×720 要 39.1 ms，640×360 要 13.1 ms，320×180 只要 6.3 ms；掩码本来就要放大成剪影，细节差一点看不出来。

**掩码语义（踩过的坑）**：`category_mask` 里 **0 = 人像、255 = 背景**。第一次探测把 0 当背景，剪影整个是反的。离线测试 `test_person_mask_marks_the_person` 固定住了这条语义（左半 >150、右半 <60）。

---

## 2. 数据契约（vision/shared.py）

```python
@dataclass BladePoint:  x, y, visibility, side="right"     # 归一化 0..1，已镜像
@dataclass HandFrame:   side, score, points                # 21 个 (x, y)
@dataclass(frozen=True) VisionFrame:
    blades, hands, bg, mask, status, infer_ms, hz, total, pub_t
```

- `bg`：480×270 BGR 字节（摄像头画面，渲染线程放大到 1280×720）
- `mask`：320×180 uint8（0/255 人像）
- `publish_status()` 只换状态、**保留最后一帧**——摄像头抖一下不会让游戏画面闪成黑屏
- 渲染线程每帧 `snapshot()` 拿一份不可变快照，锁只覆盖拷贝，不覆盖绘制

---

## 3. 渲染：怎么做出"透明人"

顺序（全部画到离屏 `QImage`，屏幕和录屏共用同一张，见 §5）：

```
摄像头画面（放大 1280×720）
  ↓ 压暗 QColor(6,8,14,135)          # 让水果和骨架更醒目
半透明人像剪影（深蓝 RGB(18,40,64) + 青色描边 RGB(120,240,235)）
  ↓
水果 / 半片 / 果汁粒子 / 飘字
  ↓
刀光轨迹 → 五指骨架 → 指尖圆环 → HUD
```

关键决定：**剪影用固定色，不用玩家自己的像素。**

第一版把摄像头像素调成淡青色再半透明叠上去，结果亮衣服的人整片发白——"透明人"看起来像一块白斑，水果完全被挡。改成固定色后：

- 人像区 = 43% 深蓝 + 57% 压暗后的房间 → 无论穿什么衣服都是同一个深蓝剪影
- 描边 = 掩码减两格腐蚀（`np.roll` 四邻域，两次）→ 8 px 青色轮廓，头肩边界清楚
- 想更透/更实：改 `game/window.py:_rebuild_vision_images()` 里的 `rgba[..., 3] = 200`

剪影的重建只在 `pub_t` 变化时做（≈17 次/秒），不在每帧 paint 里做。

---

## 4. 骨架：五种颜色 + 食指指尖

- `HAND_BONES` 24 条：拇指 0-1-2-3-4、食指 0-5-6-7-8、中指 0-9-10-11-12、无名指 0-13-14-15-16、小指 0-17-18-19-20，加手掌 5-9 / 9-13 / 13-17 / 5-17
- 每条骨链画两遍：宽 8 透明度 70 打底（辉光）+ 宽 3 透明度 240（实线），圆头圆角
- **食指指尖（8 号点）= 刀刃**：套一个半径 `15 + 5·脉冲` 的圆环 + 实心点
- 单手模式下，非当前手的骨架透明度减半——看得见，但不会让人误以为它也在切

指尖做了两级保护：小幅移动按 `HAND_SMOOTH_ALPHA = 0.6` 做 EMA；单帧跳变超过画面 35%（`MAX_TIP_JUMP`）就保持上一帧位置，连续跳才认。挥砍是连续的，模型的"瞬移"不是。

---

## 5. 性能：录屏方式必须改（踩过的坑）

加完鬼影后**渲染从 62 fps 掉到 31 fps**。原因不是绘制变慢，而是录屏用了 `self.grab()`：它会为了录像**再触发一次完整 paintEvent**，而 paintEvent 里又要重建剪影 → 一帧画两遍。

修法：paintEvent 先把整幕画到离屏 `self._canvas`，最后一步 `QPainter(self).drawImage(0, 0, self._canvas)`；录制直接 `recorder.capture(self._canvas)`。屏幕和录像共用同一张图，`grab()` 彻底不用了。

另外两个格式细节：

- 背景在**重建时**就 `scaled(..., SmoothTransformation).convertToFormat(RGB32)`，否则每次 `drawImage` 都要逐帧做一次格式转换
- 剪影重建时转 `ARGB32_Premultiplied`，这是 QPainter 混合最快的格式

实测（`--selftest 8 --visible --record`）：**61.2 fps tick / 61.3 fps paint / 视觉 29 Hz / 推理 17.3 ms**。

---

## 6. 删掉的东西：3 秒自动校准

M6 那套"量你手在画面里的活动范围，再放大映射到全屏"的前提是**背景不是摄像头画面**。现在背景就是摄像头本身，放大映射会让骨架和画面里的你对不上（手明明在屏幕左边，骨架画在中间），所以整套 `CALIB_*`、`_map_blade()`、右下角预览框、黄点/绿框全部删除，坐标一律 1:1：

```python
sx = int(blade.x * GAME_W)   # 摄像头归一化坐标 → 屏幕像素，直接线性
sy = int(blade.y * GAME_H)
```

---

## 7. 验证

**离线（不需要摄像头）** `python tests\test_hand_rules.py` → `8 checks passed` / `ALL VISION RULES OK`：
共享状态往返、`publish_status` 不清帧、刀刃=食指指尖且左右按 handedness、指尖跳变保持/小幅 EMA、离开画面的手丢刀尖、掩码语义、点到线段碰撞、刀光寿命与乱序拒绝。

**合成视觉**（`--selftest 8 --visible`）：指纹骨架 + 椭圆躯干剪影 + 食指圆环全部出现在画面里，可用于无摄像头环境的演示与回归。

| 项目 | 结果 |
|---|---|
| tick / paint | 61.2 / 61.3 fps |
| 视觉 | 29 Hz（合成 30Hz 节拍） |
| 推理 | 17.3 ms（手 + 分割） |
| 玩法 | spawned 7 / sliced 7 / missed 0 / PASS |

**真机**（`--camera-live --camera 1 --visible`）：62.2 fps / 16~17 Hz / 推理 17.5 ms / PASS；人不在镜头前时 `hands=0`、`blades_in_play=0`，画面提示"没检测到手"。

真机剪影效果（同一帧喂进分割 + 窗口同款合成逻辑）：`demo/mask-overlay.png`；掩码本身：`demo/mask-probe.png`。

---

## 8. 已知局限

- **人像掩码按 320×180 上采样 4 倍**，边缘有 4~8 px 阶梯；运动中不明显，静止截图能看出来。想更细就把 `MASK_W/MASK_H` 提到 480×270（+3 ms/帧）。
- **摄像头只有 16.6 帧/秒**（曝光 ~60 ms，见 M7），骨架也是这个频率更新——视觉上骨架比水果"慢半拍"，属于物理限制。
- 分割模型是 selfie 版，**只认一个最显著的人**；两个人同时出现在画面里只会抠出最大的那个。
- 手被身体挡住时（比如手垂在桌子下面）会出现"剪影更新慢于骨架"的错觉：骨架来自手部模型的预测框，掩码来自分割模型，两者分辨率与延迟都不同。
