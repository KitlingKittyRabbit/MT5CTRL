import time
import os
import dotenv
import mt5ctrl


def get_env(name: str) -> str:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        raise ValueError(f"环境变量 {name} 未设置")
    return value


def parse_bool(value: str) -> bool:
    return value.strip().lower() in ["1", "true", "yes", "y", "on"]


# 从 .env 导入账户、品种与参数
dotenv.load_dotenv()

account = int(get_env("MT5_ACCOUNT"))
server = get_env("MT5_SERVER")
password = get_env("MT5_PASSWORD")
category_a = get_env("SPREAD_REV_CATEGORY_A")
category_b = get_env("SPREAD_REV_CATEGORY_B")
n_days = int(get_env("SPREAD_REV_N_DAYS"))
lot_b = float(get_env("SPREAD_REV_LOT_B"))

rsi_period = int(get_env("SPREAD_REV_RSI_PERIOD"))
rsi_overbought = float(get_env("SPREAD_REV_RSI_OVERBOUGHT"))
rsi_oversold = float(get_env("SPREAD_REV_RSI_OVERSOLD"))
atr_period = int(os.getenv("SPREAD_REV_ATR_PERIOD", "14"))
min_atr = float(os.getenv("SPREAD_REV_MIN_ATR", "0.0"))
stop_loss_atr = float(os.getenv("SPREAD_REV_STOP_LOSS_ATR", "2.0"))
timeframe = get_env("SPREAD_REV_TIMEFRAME")
skip_weekend = parse_bool(get_env("SPREAD_REV_SKIP_WEEKEND"))
adf_threshold = float(get_env("SPREAD_REV_ADF_THRESHOLD"))

signal = mt5ctrl.Signal(account=account, password=password,
                        server=server)  # type: ignore

min_lot_a = signal.get_min_lot(category_a)
min_lot_b = signal.get_min_lot(category_b)
print(f"品种 {category_a} 最小手数: {min_lot_a}")
print(f"品种 {category_b} 最小手数: {min_lot_b}")
print("开始价差RSI反转监控...")

while True:
    sig = signal.spread_reversal_signal(
        category_a,
        category_b,
        timeframe,  # type: ignore[arg-type]
        n_days=n_days,
        rsi_period=rsi_period,
        rsi_overbought=rsi_overbought,
        rsi_oversold=rsi_oversold,
        atr_period=atr_period,
        min_atr=min_atr,
        skip_weekend=skip_weekend,
        adf_threshold=adf_threshold,
    )

    print(sig['adf_result'], sig['rsi_value'], sig['market_all_open'])

    if sig['adf_result'] and sig['market_all_open'] and sig['signal'] in ['long_a,short_b', 'short_a,long_b']:
        print(f"检测到信号:{sig['signal']}，开始下单...")
        a_direction, b_direction = (
            'long', 'short') if sig['signal'] == 'long_a,short_b' else ('short', 'long')

        lot_a_calc = round(lot_b * sig['beta'], 2)
        lot_a = max(min_lot_a, lot_a_calc)
        if lot_a != lot_a_calc:
            print(f"警告：计算手数 {lot_a_calc} 低于最小值 {min_lot_a}，已调整为 {lot_a}")

        order_a = mt5ctrl.Order(category_a, a_direction, lot=lot_a,
                                account=account, server=server, password=password)  # type: ignore
        order_b = mt5ctrl.Order(category_b, b_direction, lot=lot_b,
                                account=account, server=server, password=password)  # type: ignore

        if order_a.retcode != 10009 or order_b.retcode != 10009:
            print("下单失败，重新监控信号...")
            if order_a.retcode == 10009:
                order_a.close_order()
            if order_b.retcode == 10009:
                order_b.close_order()
            time.sleep(1)
            continue
            
        entry_spread = sig.get('current_spread')
        entry_atr = sig.get('atr_value')
        entry_direction = sig['signal']

        while True:
            sig = signal.spread_reversal_signal(
                category_a,
                category_b,
                timeframe,  # type: ignore[arg-type]
                n_days=n_days,
                rsi_period=rsi_period,
                rsi_overbought=rsi_overbought,
                rsi_oversold=rsi_oversold,
                atr_period=atr_period,
                min_atr=min_atr,
                skip_weekend=skip_weekend,
                adf_threshold=adf_threshold,
            )
            
            # 检查止损
            is_stop_loss = False
            current_spread = sig.get('current_spread')
            if current_spread is not None and entry_spread is not None and entry_atr is not None:
                if entry_direction == 'long_a,short_b':
                    adverse_move = entry_spread - current_spread
                else:
                    adverse_move = current_spread - entry_spread
                
                if adverse_move > stop_loss_atr * entry_atr:
                    print(f"触发止损！不利移动 {adverse_move:.5f} > {stop_loss_atr * entry_atr:.5f}")
                    is_stop_loss = True
            
            if (sig['signal'] == 'close_position' and sig['market_all_open']) or is_stop_loss:
                print("平仓信号触发" if not is_stop_loss else "执行止损平仓")
                order_a.close_order()
                order_b.close_order()
                break
            time.sleep(1)
    time.sleep(1)
