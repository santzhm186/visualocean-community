# 代码标准 · 暮色唱片室

> 地位：本项目命名与缩写的唯一白名单。
> 义务：先查重 → 不存在才新建 → 同次改动登记 → 注释写清含义、单位与消费者。

## 1 · 三个命名空间

| 命名空间 | 形态 | 用在哪里 |
| --- | --- | --- |
| 公式 / 思考符号 | 可含下标、希腊字母 | 设计说明、文档 |
| 代码 / 数据标识符 | ASCII camelCase 或 kebab-case | HTML、CSS、JS |
| 显示名 | 中文、英文短语 | 玩家可见界面 |

## 2 · 拼法裁定

- 音频上下文统一写 `AudioContext`，不用 `audioCtx` 作为全局名；实例字段使用 `audioEngine.ctx`。
- 曲目统一写 `track`，不使用 `song` / `item` 指代同一层概念。
- 唱臂统一写 `arm`，A / B 两种值只允许 `"a"`、`"b"`。

## 3 · 登记表（唯一白名单）

| 名称 | 含义 | 单位 | 归属 | 谁消费 | 反例 |
| --- | --- | --- | --- | --- | --- |
| `TRACKS` | 曲目配置数组 | — | 数据层 | 列表、播放器、唱片标签 | `SONGS`、`playlistData` |
| `GROOVES` | 按曲目索引取用的鼓组 / 贝斯节奏型 | 16 分音符 step | 数据层 | `renderTrack` | `BEATS`、`rhythm` |
| `state.trackIndex` | 当前曲目索引，0-based | index | 页面状态 | UI、播放器、进度 | `current`、`now` |
| `state.playing` | 是否正在发声 | boolean | 页面状态 | 唱片旋转、按钮、频谱 | `isPlay`、`started` |
| `state.loading` | 是否正在渲染 / 准备曲目 | boolean | 页面状态 | 播放按钮、状态灯 | `buffering`、`waiting` |
| `state.elapsedBase` | 本次续播之前累计的曲目秒数 | s | 页面状态 | 进度、续播偏移、唱臂角度 | `position`、`currentTime` |
| `state.startedAt` | 本次续播段落开始时 `AudioContext.currentTime` 的值 | s | 页面状态 | `getElapsedSeconds` | `startTime`、`beginAt` |
| `state.requestId` | 异步播放请求的世代号，用来丢弃过期结果 | int | 页面状态 | `beginPlayback`、`selectTrack` | `token`、`seq` |
| `state.arm` | 当前唱臂标识 | `"a"` / `"b"` | 页面状态 | 唱臂高亮、落针角度 | `armId`、`tonearm` |
| `state.volume` | 主音量，0–100 | % | 页面状态 | 主增益、旋钮、电平柱 | `vol`、`gainValue` |
| `state.autoAdvanceGuard` | 防止自动切歌在一次循环里重复触发 | boolean | 页面状态 | `animationLoop` | `autoNext`、`lock` |
| `audioEngine.ctx` | 实时音频上下文 | — | 音频层 | 全部音频节点 | `ac`、`audioCtx` |
| `audioEngine.master` | 主音量增益节点，位于分析器之前 | GainNode | 音频层 | 音量旋钮、主输出 | `mainGain`、`volumeNode` |
| `audioEngine.trackBus` | 曲目总线，所有曲目声源先汇总到这里 | GainNode | 音频层 | `beginPlayback`、分析器 | `musicBus`、`sourceBus` |
| `audioEngine.analyser` | 实时频谱分析节点 | AnalyserNode | 音频层 | Canvas 频谱 | `fft`、`meter` |
| `audioEngine.crackleGain` | 黑胶底噪与爆豆声的增益 | GainNode | 音频层 | 播放 / 暂停过渡 | `noiseGain`、`hiss` |
| `bufferCache` | 已渲染曲目循环的缓存，值为 Promise 或 AudioBuffer | Map<index, Promise 或 AudioBuffer> | 音频层 | `getTrackBuffer` | `audioCache`、`songs` |
| `BAR_COUNT` | 频谱柱数量，固定为 52 | count | 频谱层 | Canvas 绘制 | `barNum`、`columns` |
| `spectrumBars` | 频谱柱当前高度，0–1 | ratio | 频谱层 | Canvas 绘制 | `levels`、`bars` |
| `spectrumPeaks` | 频谱峰值帽高度，0–1 | ratio | 频谱层 | Canvas 绘制 | `peakValues`、`caps` |
| `--knob-angle` | 音量旋钮当前角度，范围 −135°–135° | deg | CSS | `.knob-face` | `--angle`、`--rotate` |
| `--tick-angle` | 单根刻度线相对圆心的角度 | deg | CSS | `.knob-tick` | `--tick`、`--deg` |
| `--arm-rest` | 唱臂停靠角度 | deg | CSS | `.tonearm` | `--parkAngle` |
| `--arm-angle` | 唱臂当前落针角度，随曲目进度增加 | deg | CSS | `.tonearm.is-active` | `--needleAngle`、`--playPos` |
| `--accent` | 当前曲目的强调色 | CSS color | CSS | 进度条、曲目号、刻度 | `--theme`、`--mainColor` |
| `--label-bg` | 唱片中心标签底色 | CSS color | CSS | `.record-label` | `--label`、`--paper` |
| `--level` | 单根装饰电平柱当前宽度 | % | CSS | `.output-meter span::after` | `--width`、`--bar` |

`TRACKS` 的字段固定为：`title`（显示名）、`latin`（英文副标题）、`artist`（显示名）、
`duration`（秒）、`bpm`（拍/分）、`keyName`（调性显示名）、`accent` / `labelBg`（CSS 颜色）、
`chords`（MIDI 音高数组）、`arp`（和弦音索引，`-1` 为休止）。新增字段必须先补进本表。

## 4 · 门禁口径

- 硬失败：新增数据键或 DTO 字段未在本表登记。
- 软报告：新增 public 函数 / 常量未登记时只提示，不阻断。
- 单位后缀：时间用 `Seconds` / `Ms` 或 `duration`、`elapsedBase` 这类明确语义；角度用 `angle`。
- 注释质量由评审负责，脚本不假装能检查。

## 5 · 变更记录

| 日期 | 变更 |
| --- | --- |
| 2026-10-16 | 建立项目命名白名单，登记黑胶播放器核心状态、音频节点、频谱与 CSS 变量。 |
