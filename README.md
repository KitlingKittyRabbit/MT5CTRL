# MT5CTRL

## 概览
MT5CTRL 是一个基于 Python 的 MetaTrader 5 (MT5) 自动化交易与回测控制库。它封装了 MT5 底层 API，覆盖登录、行情、下单、统计分析，并内置一套可直接跑实盘/回测的配对交易方案（ADF + Huber 回归 Beta + Z-Score）。

**特性**
- MT5 登录与下单封装：最小手数查询、双腿同步下单/平仓。
- 配对交易信号：滚动窗口的 Beta、价差、ADF p-value、Z-Score，含开/平/止损逻辑与周末跳过控制。
- 价差反转信号：基于回归价差的 RSI 超买/超卖反转，含 ADF 平稳性过滤。
- 回测引擎：支持信号/执行不同时间粒度，滚动统计，合约乘数、交易成本、再采样收益等指标。
- 脚本即用：配对交易 & 价差反转均提供监控、回测、参数优化脚本。

## 环境要求与安装
- 已安装并能正常运行的 MetaTrader 5 客户端（需与 Python 同机）。
- Python 3.8+。
- 依赖：`MetaTrader5`, `pandas`, `numpy`, `statsmodels`, `scikit-learn`, `pytz`, `python-dotenv`。

**从 GitHub 安装（推荐）**
```bash
pip install "git+https://github.com/yourname/MT5CTRL.git"
```

**本地开发安装**
```bash
pip install -e .
```

**仅装核心依赖**
```bash
pip install MetaTrader5 pandas numpy statsmodels scikit-learn pytz python-dotenv
```

## 目录结构
- `mt5ctrl.py`：核心库，提供登录、行情、下单、配对交易与价差反转信号、回测能力。
- `trade/pair_trade/pair_trade.py`：配对交易实盘/模拟盘监控脚本。
- `trade/spread_reversal/spread_reversal.py`：价差 RSI 反转监控脚本。
- `backtest/pair_trade/backtest.py`：配对交易回测脚本。
- `backtest/pair_trade/optimize.py`：配对交易参数搜索。
- `backtest/spread_reversal/backtest.py`：价差反转回测脚本。
- `backtest/spread_reversal/optimize.py`：价差反转参数搜索。

## 配置 (.env)
每个脚本目录使用独立的 `.env`。布尔值支持 `1/true/yes/on`。

### 通用账户配置
```ini
MT5_ACCOUNT=你的MT5账号
MT5_PASSWORD=你的MT5密码
MT5_SERVER=你的MT5服务器名称
```

### 实盘/模拟盘监控 - 配对 (`trade/pair_trade/.env` 示例)
```ini
MT5_ACCOUNT=123456
MT5_PASSWORD=your_password
MT5_SERVER=YourBroker-Server
PAIR_TRADE_CATEGORY_A=EURUSD
PAIR_TRADE_CATEGORY_B=GBPUSD
PAIR_TRADE_N_DAYS=30
PAIR_TRADE_LOT_B=0.10              # B腿基础手数，A腿按 Beta 自动调整且不低于最小手数
PAIR_TRADE_TIMEFRAME=M5            # M1/M5/M15/M30/H1/H4/D1
PAIR_TRADE_ADF_THRESHOLD=0.05
PAIR_TRADE_MIN_ENTRY_ZSCORE=1.6
PAIR_TRADE_MAX_ENTRY_ZSCORE=2.1
PAIR_TRADE_TAKE_PROFIT_ZSCORE=0.8
PAIR_TRADE_STOP_LOSS_ZSCORE=2.2
PAIR_TRADE_SKIP_WEEKEND=true
```

### 回测 (`backtest/pair_trade/.env` 示例)
```ini
MT5_ACCOUNT=123456
MT5_PASSWORD=your_password
MT5_SERVER=YourBroker-Server
PAIR_TRADE_CATEGORY_A=EURUSD
PAIR_TRADE_CATEGORY_B=GBPUSD
PAIR_TRADE_N_DAYS=30

BACKTEST_SIGNAL_TIMEFRAME=M15      # 统计窗口粒度
BACKTEST_TRADING_TIMEFRAME=M1      # 交易执行粒度，可为 S1
BACKTEST_START_TIME=2024-01-01 00:00
BACKTEST_END_TIME=2024-02-01 00:00
BACKTEST_ADF_THRESHOLD=0.05
BACKTEST_MIN_ENTRY_ZSCORE=1.6
BACKTEST_MAX_ENTRY_ZSCORE=2.1
BACKTEST_TAKE_PROFIT_ZSCORE=0.8
BACKTEST_STOP_LOSS_ZSCORE=2.2
BACKTEST_SKIP_WEEKEND=true

BACKTEST_PRINCIPAL=10000
BACKTEST_TOTAL_LOT=0.20
BACKTEST_RESAMPLE_RULE=D           # 权益曲线再采样频率，见 pandas resample 规则
BACKTEST_TRADING_COST_A=5          # 每手交易成本（含点差+手续费）
BACKTEST_TRADING_COST_B=5
BACKTEST_CONTRACT_SIZE_A=100000
BACKTEST_CONTRACT_SIZE_B=100000
BACKTEST_OUTPUT_DIR=./result

### 实盘/模拟盘监控 - 价差反转 (`trade/spread_reversal/.env` 示例)
```ini
MT5_ACCOUNT=123456
MT5_PASSWORD=your_password
MT5_SERVER=YourBroker-Server
SPREAD_REV_CATEGORY_A=EURUSD
SPREAD_REV_CATEGORY_B=GBPUSD
SPREAD_REV_N_DAYS=30
SPREAD_REV_LOT_B=0.10              # B腿基础手数，A腿按 Beta 调整且不低于最小手数
SPREAD_REV_TIMEFRAME=M5            # M1/M5/M15/M30/H1/H4/D1
SPREAD_REV_RSI_PERIOD=14
SPREAD_REV_RSI_OVERBOUGHT=70
SPREAD_REV_RSI_OVERSOLD=30
SPREAD_REV_SKIP_WEEKEND=true
SPREAD_REV_ADF_THRESHOLD=0.05
```

### 回测 - 价差反转 (`backtest/spread_reversal/.env` 示例)
```ini
MT5_ACCOUNT=123456
MT5_PASSWORD=your_password
MT5_SERVER=YourBroker-Server
SPREAD_REV_CATEGORY_A=EURUSD
SPREAD_REV_CATEGORY_B=GBPUSD
SPREAD_REV_N_DAYS=30

BACKTEST_SIGNAL_TIMEFRAME=M15      # 统计窗口粒度
BACKTEST_TRADING_TIMEFRAME=M1      # 交易执行粒度，可为 S1
BACKTEST_START_TIME=2024-01-01 00:00
BACKTEST_END_TIME=2024-02-01 00:00
BACKTEST_ADF_THRESHOLD=0.05
BACKTEST_SKIP_WEEKEND=true

SPREAD_REV_RSI_PERIOD=14
SPREAD_REV_RSI_OVERBOUGHT=70
SPREAD_REV_RSI_OVERSOLD=30

BACKTEST_PRINCIPAL=10000
BACKTEST_TOTAL_LOT=0.20
BACKTEST_RESAMPLE_RULE=D
BACKTEST_TRADING_COST_A=5
BACKTEST_TRADING_COST_B=5
BACKTEST_CONTRACT_SIZE_A=100000
BACKTEST_CONTRACT_SIZE_B=100000
BACKTEST_OUTPUT_DIR=./result

# 优化用可选参数网格
BACKTEST_OPT_N_DAYS_LIST=20,30,40
BACKTEST_OPT_RSI_PERIOD_LIST=10,14,20
BACKTEST_OPT_RSI_OVERBOUGHT_LIST=65,70,75
BACKTEST_OPT_RSI_OVERSOLD_LIST=25,30,35
```
```

## 快速开始
1) 安装依赖并准备 `.env`（按上方示例）。

**回测**
```bash
# 配对
python backtest/pair_trade/backtest.py
# 价差反转
python backtest/spread_reversal/backtest.py
```
生成：`bs_point.csv`、`trade_log.csv`、`equity_curve.csv`。

**实盘/模拟盘监控**
```bash
# 配对
python trade/pair_trade/pair_trade.py
# 价差反转
python trade/spread_reversal/spread_reversal.py
```
价差反转以 RSI 超买/超卖反转 + ADF 平稳过滤触发开仓，RSI 穿越 50 线平仓。

## 参数提示
- `PAIR_TRADE_MIN_ENTRY_ZSCORE` 必须大于 1；止盈阈值通常小于进场阈值以避免频繁反向。
- `PAIR_TRADE_SKIP_WEEKEND=true` 适合外汇等休市品种，7x24 品种请设为 false。
- 回测时 `BACKTEST_TOTAL_LOT` 结合合约乘数决定名义敞口，注意保证金约束。

## 许可与贡献
本项目为个人量化交易工具库，可按需修改与扩展，欢迎新增策略模块或优化 MT5 交互逻辑。