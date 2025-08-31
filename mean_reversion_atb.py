import os
import pandas as pd
import numpy as np
import time
import requests
import json
import hmac
import base64
import random
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from collections import deque
import logging
import threading

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

log_to_file = logging.getLogger('Agent')
log_to_file.setLevel(logging.INFO)
file_handler2 = logging.FileHandler('app.log')
formatter2 = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
file_handler2.setFormatter(formatter2)
log_to_file.addHandler(file_handler2)


log_to_file.info('Initialized')


curr_envelopes = {}
curr_price = 0


@dataclass
class MarketData:
    """Container for market data"""
    timestamp: float
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class Position:
    """Container for position information"""
    band: int  # Which multiplier band triggered the entry
    side: str  # 'long' or 'short'
    entry_price: float
    size: float
    timestamp: float
    commission: float = 0.0


@dataclass
class Trade:
    """Container for completed trade information"""
    band: int
    side: str
    entry_price: float
    exit_price: float
    size: float
    pnl: float
    commission: float
    timestamp: float


class UnifiedKernelEstimator:
    """UNIFIED Nadaraya-Watson Kernel Estimator - used by both bot and Flask"""

    @staticmethod
    def nadaraya_watson_estimator_causal(closes, bandwidth):
        """Causal Nadaraya-Watson estimator - exactly as used in bot"""
        n = len(closes)
        trend = np.zeros(n)
        X = np.arange(n)

        for t in range(n):
            Xpast = X[:t + 1]
            ClosesPast = closes[:t + 1]
            weights = np.exp(-0.5 * ((Xpast - t) / bandwidth) ** 2)
            weights_sum = weights.sum()
            if weights_sum > 0:
                weights /= weights_sum
                trend[t] = np.sum(weights * ClosesPast)
            else:
                trend[t] = ClosesPast[-1] if len(ClosesPast) > 0 else closes[t]

        return trend

    @staticmethod
    def nadaraya_watson_envelopes_causal(closes, bandwidth, multipliers):
        """Calculate envelopes with EXACT same logic as bot, but with Pandas expanding mean"""
        trend = UnifiedKernelEstimator.nadaraya_watson_estimator_causal(closes, bandwidth)

        # Calculate rolling MAD using Pandas expanding mean
        deviations = np.abs(closes - trend)
        rolling_mad = (pd.Series(deviations)
                       .rolling(window=200, min_periods=200)
                       .mean()
                       .to_numpy())

        envelopes = {"trend": trend}

        for m in multipliers:
            upper = trend + m * rolling_mad
            lower = trend - m * rolling_mad
            envelopes[f"upper_{m}"] = upper
            envelopes[f"lower_{m}"] = lower

        return envelopes


class KernelTradingStrategy:
    """Optimized Kernel-based trading strategy implementation"""

    def __init__(self, bandwidth=60, multipliers=(5, 10, 15), sma_window=90, commission_rate=0.0006):
        self.bandwidth = bandwidth
        self.multipliers = multipliers
        self.sma_window = sma_window
        self.commission_rate = commission_rate

        self.data_buffer = []  # Increased buffer for larger bandwidth
        self.positions = []  # Active positions
        self.trade_history = []

        self.balance = 10000  # Starting balance
        self.initial_balance = 10000

        # Track open positions by band to prevent multiple entries
        self.open_positions_by_band = {m: {"long": False, "short": False} for m in self.multipliers}

    def calculate_indicators(self) -> Optional[Dict[str, Any]]:
        """Calculate all indicators needed for the strategy using UNIFIED estimator"""
        if len(self.data_buffer) < max(self.bandwidth, self.sma_window):
            return None

        # Convert buffer to arrays
        closes = np.array([data.close for data in self.data_buffer])

        # Calculate kernel envelopes using UNIFIED estimator
        envelopes = UnifiedKernelEstimator.nadaraya_watson_envelopes_causal(
            closes, self.bandwidth, self.multipliers
        )

        global curr_envelopes
        curr_envelopes = envelopes

        # Calculate SMA
        df = pd.DataFrame({'close': closes})
        sma = df['close'].rolling(window=self.sma_window).mean().values

        # Get current values (last in arrays)
        current_indicators = {
            'trend': float(envelopes['trend'][-1]),
            'sma': float(sma[-1])
        }

        # Add envelope levels
        for m in self.multipliers:
            current_indicators[f'upper_{m}'] = float(envelopes[f'upper_{m}'][-1])
            current_indicators[f'lower_{m}'] = float(envelopes[f'lower_{m}'][-1])

        return current_indicators

    def generate_signals(self, current_price: float, high: float, low: float, indicators: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate trading signals based on optimized strategy rules"""
        signals = []

        if indicators is None:
            return signals

        # Entry signals - check each multiplier band (only if not already open)
        for m in self.multipliers:
            upper = indicators[f'upper_{m}']
            lower = indicators[f'lower_{m}']

            # Long signal - price below lower band and no existing long position for this band
            if low < lower and not self.open_positions_by_band[m]["long"]:
                signals.append({
                    'action': 'buy',
                    'band': m,
                    'price': current_price,
                    'reason': f'Price below lower band {m} ({current_price:.2f} < {lower:.2f})'
                })

            # Short signal - price above upper band and no existing short position for this band
            elif high > upper and not self.open_positions_by_band[m]["short"]:
                signals.append({
                    'action': 'sell',
                    'band': m,
                    'price': current_price,
                    'reason': f'Price above upper band {m} ({current_price:.2f} > {upper:.2f})'
                })

        # Exit signals - check against trend (not SMA as in comment)
        trend = indicators['trend']
        exit_signals = []

        for pos in list(self.positions):
            if pos.side == 'long' and high >= trend:
                exit_signals.append({
                    'action': 'close_long',
                    'position': pos,
                    'price': current_price,
                    'reason': f'Long exit: price >= trend ({current_price:.2f} >= {trend:.2f})'
                })

            elif pos.side == 'short' and low <= trend:
                exit_signals.append({
                    'action': 'close_short',
                    'position': pos,
                    'price': current_price,
                    'reason': f'Short exit: price <= trend ({current_price:.2f} <= {trend:.2f})'
                })

        signals.extend(exit_signals)
        return signals

    def execute_signal(self, signal: Dict[str, Any], position_size: float = 0.001) -> Optional[Dict[str, Any]]:
        """Execute a trading signal with improved position tracking"""
        action = signal['action']
        price = signal['price']

        if action == 'buy':
            # Open long position
            commission = price * self.commission_rate * position_size
            position = Position(
                band=signal['band'],
                side='long',
                entry_price=price,
                size=position_size,
                timestamp=time.time(),
                commission=commission
            )
            self.positions.append(position)
            self.balance -= commission

            # Mark this band as having an open long position
            self.open_positions_by_band[signal['band']]["long"] = True

            logger.info(f"Opened LONG position: band={signal['band']}, price={price:.2f}, size={position_size}")
            log_to_file.info(f"Opened LONG position: band={signal['band']}, price={price:.2f}, size={position_size}")

            return {
                'type': 'market_buy',
                'symbol': 'BTCUSDT',
                'size': position_size,
                'price': price,
                'position_id': len(self.positions) - 1
            }

        elif action == 'sell':
            # Open short position
            commission = price * self.commission_rate * position_size
            position = Position(
                band=signal['band'],
                side='short',
                entry_price=price,
                size=position_size,
                timestamp=time.time(),
                commission=commission
            )
            self.positions.append(position)
            self.balance -= commission

            # Mark this band as having an open short position
            self.open_positions_by_band[signal['band']]["short"] = True

            logger.info(f"Opened SHORT position: band={signal['band']}, price={price:.2f}, size={position_size}")
            log_to_file.info(f"Opened SHORT position: band={signal['band']}, price={price:.2f}, size={position_size}")


            return {
                'type': 'market_sell',
                'symbol': 'BTCUSDT',
                'size': position_size,
                'price': price,
                'position_id': len(self.positions) - 1
            }

        elif action in ['close_long', 'close_short']:
            # Close existing position
            position = signal['position']
            exit_commission = price * self.commission_rate * position.size

            # Calculate PnL
            if position.side == 'long':
                raw_pnl = (price - position.entry_price) * position.size
            else:
                raw_pnl = (position.entry_price - price) * position.size

            total_commission = position.commission + exit_commission
            net_pnl = raw_pnl - total_commission

            # Record trade
            trade = Trade(
                band=position.band,
                side=position.side,
                entry_price=position.entry_price,
                exit_price=price,
                size=position.size,
                pnl=net_pnl,
                commission=total_commission,
                timestamp=time.time()
            )
            self.trade_history.append(trade)
            self.balance += net_pnl

            # Mark this band as no longer having an open position of this type
            self.open_positions_by_band[position.band][position.side] = False

            # Remove position
            if position in self.positions:
                self.positions.remove(position)

            logger.info(
                f"Closed {position.side.upper()} position: band={position.band}, entry={position.entry_price:.2f}, exit={price:.2f}, pnl={net_pnl:.2f}")

            log_to_file.info(
                f"Closed {position.side.upper()} position: band={position.band}, entry={position.entry_price:.2f}, exit={price:.2f}, pnl={net_pnl:.2f}")

            return {
                'type': 'close_position',
                'symbol': 'BTCUSDT',
                'side': position.side,
                'size': position.size,
                'price': price,
                'pnl': net_pnl,
                'band': position.band
            }

        return None

    def get_portfolio_status(self) -> Dict[str, Any]:
        """Get current portfolio status with enhanced metrics"""
        total_pnl = sum(trade.pnl for trade in self.trade_history)
        win_trades = sum(1 for trade in self.trade_history if trade.pnl > 0)
        total_trades = len(self.trade_history)
        win_rate = (win_trades / total_trades * 100) if total_trades > 0 else 0

        # Calculate equity curve for Sharpe ratio
        equity_values = []
        running_balance = self.initial_balance
        for trade in self.trade_history:
            running_balance += trade.pnl
            equity_values.append(running_balance)

        # Add current unrealized PnL
        current_unrealized = sum(self._calculate_unrealized_pnl(pos) for pos in self.positions)
        current_equity = self.balance + current_unrealized

        sharpe_ratio = self._calculate_sharpe_ratio(equity_values + [current_equity])

        return {
            'balance': self.balance,
            'total_pnl': total_pnl,
            'unrealized_pnl': current_unrealized,
            'current_equity': current_equity,
            'open_positions': len(self.positions),
            'total_trades': total_trades,
            'win_rate': win_rate,
            'sharpe_ratio': sharpe_ratio,
            'positions': [
                {
                    'band': pos.band,
                    'side': pos.side,
                    'entry_price': pos.entry_price,
                    'size': pos.size,
                    'unrealized_pnl': self._calculate_unrealized_pnl(pos)
                }
                for pos in self.positions
            ],
            'position_status': self.open_positions_by_band
        }

    def _calculate_unrealized_pnl(self, position: Position) -> float:
        """Calculate unrealized PnL for a position"""
        if not self.data_buffer:
            return 0.0

        current_price = self.data_buffer[-1].close

        if position.side == 'long':
            return (current_price - position.entry_price) * position.size
        else:
            return (position.entry_price - current_price) * position.size

    def _calculate_sharpe_ratio(self, equity_values: List[float], periods_per_year=365 * 24 * 4) -> float:
        """Calculate Sharpe ratio from equity values"""
        if len(equity_values) < 2:
            return 0.0

        equity = np.array(equity_values)
        returns = np.diff(equity) / equity[:-1]

        std = returns.std()
        if std == 0:
            return 0.0

        sharpe = (returns.mean() / std) * np.sqrt(periods_per_year)
        return float(sharpe)


class MarketDataProvider:
    """Enhanced market data provider for Bitget with 15m candles"""

    def __init__(self, symbol: str = "BTCUSDT"):
        self.symbol = symbol

    def fetch_historical_data(self, limit: int = 200):
        """Fetch historical market data (increased limit for larger bandwidth)"""
        url = "https://api.bitget.com/api/v2/mix/market/history-candles"
        params = {
            "symbol": self.symbol,
            "granularity": "15m",  # 15-minute candles
            "limit": str(limit),
            "productType": "usdt-futures"
        }

        try:
            response = requests.get(url, params=params, timeout=20)
            if response.status_code == 200:
                data = response.json()
                market_data = []
                timestamps = []

                for candle in reversed(data['data']):  # Reverse to get chronological order
                    market_data.append(MarketData(
                        timestamp=float(candle[0]),
                        open=float(candle[1]),
                        high=float(candle[2]),
                        low=float(candle[3]),
                        close=float(candle[4]),
                        volume=float(candle[5])
                    ))
                    timestamps.append(candle[0])


                return market_data, timestamps
            else:
                logger.error(f"Failed to fetch historical data: {response.status_code}")
                log_to_file.error(f"Failed to fetch historical data: {response.status_code}")

                return []
        except Exception as e:
            logger.error(f"Error fetching historical data: {e}")
            log_to_file.error(f"Error fetching historical data: {e}")

            return []

    def get_current_price(self):
        """Get current price and intrabar high/low"""
        ticker_url = "https://api.bitget.com/api/v2/mix/market/ticker"
        candle_url = "https://api.bitget.com/api/v2/mix/market/candles"

        params = {
            "symbol": self.symbol,
            "productType": "usdt-futures"
        }

        try:
            # Fetch last price from ticker
            ticker_resp = requests.get(ticker_url, params=params, timeout=10)
            if ticker_resp.status_code != 200:
                logger.error(f"Failed to fetch current price: {ticker_resp.status_code}")
                return None

            last_price = float(ticker_resp.json()['data'][0]['lastPr'])

            # Fetch current intrabar high/low from candles (example: 1m candle)
            candle_params = {
                "symbol": self.symbol,
                "granularity": "60",  # 1 minute intrabar
                "limit": "1",  # get the latest candle only
                "productType": "usdt-futures"
            }
            candle_resp = requests.get(candle_url, params=candle_params, timeout=10)
            if candle_resp.status_code != 200:
                logger.error(f"Failed to fetch candle data: {candle_resp.status_code}")
                return {"last_price": last_price, "high": None, "low": None}

            cdata = candle_resp.json()['data'][0]
            # Response format is typically: [timestamp, open, high, low, close, volume]
            bar_high = float(cdata[2])
            bar_low = float(cdata[3])

            return last_price, bar_high, bar_low

        except Exception as e:
            logger.error(f"Error fetching current price and intrabar high/low: {e}")
            return None


class BitgetTradeExecutor:
    """Enhanced trade executor with better error handling"""

    def __init__(self, api_key: str, api_secret: str, passphrase: str):
        self.api_key = api_key
        self.api_secret = api_secret
        self.passphrase = passphrase
        self.base_url = "https://api.bitget.com"

    def get_timestamp(self) -> str:
        return str(int(time.time() * 1000))

    def sign(self, message: str) -> str:
        mac = hmac.new(
            bytes(self.api_secret, encoding='utf8'),
            bytes(message, encoding='utf-8'),
            digestmod='sha256'
        )
        return base64.b64encode(mac.digest()).decode()

    def execute_market_order(self, side: str, symbol: str, size: float) -> Dict[str, Any]:
        """Execute a market order with enhanced error handling"""
        timestamp = self.get_timestamp()
        random_digits = random.randint(100000000000000, 999999999999999)

        request_path = "/api/v2/mix/order/place-order"
        params = {
            "symbol": symbol,
            "productType": "usdt-futures",
            "marginMode": "isolated",
            "marginCoin": "USDT",
            "size": str(size),
            "side": side,
            "tradeSide": "open",
            "orderType": "market",
            "force": "gtc",
            "clientOid": str(random_digits),
            "reduceOnly": "NO"
        }

        body = json.dumps(params)
        pre_hash = timestamp + "POST" + request_path + body
        signature = self.sign(pre_hash)

        headers = {
            'ACCESS-KEY': self.api_key,
            'ACCESS-SIGN': signature,
            'ACCESS-PASSPHRASE': self.passphrase,
            'ACCESS-TIMESTAMP': timestamp,
            'locale': 'en-US',
            'Content-Type': 'application/json'
        }

        try:
            response = requests.post(
                f"{self.base_url}{request_path}",
                headers=headers,
                data=body,
                timeout=10
            )
            result = response.json()

            if response.status_code == 200 and result.get('code') == '00000':
                logger.info(f"Order executed successfully: {side} {size} {symbol}")
                log_to_file.info(f"Order executed successfully: {side} {size} {symbol}")

                return result
            else:
                logger.error(f"Order execution failed: {result}")
                log_to_file.error(f"Order execution failed: {result}")

                return {"error": result}

        except Exception as e:
            logger.error(f"Error executing market order: {e}")
            log_to_file.error(f"Error executing market order: {e}")

            return {"error": str(e)}

    def close_position(self, symbol: str, hold_side: str) -> Dict[str, Any]:
        """Close a position with enhanced error handling"""
        timestamp = self.get_timestamp()

        request_path = "/api/v2/mix/order/close-positions"
        params = {
            "symbol": symbol,
            "productType": "usdt-futures",
            "holdSide": hold_side
        }

        body = json.dumps(params)
        pre_hash = timestamp + "POST" + request_path + body
        signature = self.sign(pre_hash)

        headers = {
            'ACCESS-KEY': self.api_key,
            'ACCESS-SIGN': signature,
            'ACCESS-PASSPHRASE': self.passphrase,
            'ACCESS-TIMESTAMP': timestamp,
            'locale': 'en-US',
            'Content-Type': 'application/json'
        }

        try:
            response = requests.post(
                f"{self.base_url}{request_path}",
                headers=headers,
                data=body,
                timeout=10
            )
            result = response.json()

            if response.status_code == 200 and result.get('code') == '00000':
                logger.info(f"Position closed successfully: {hold_side} {symbol}")
                log_to_file.info(f"Position closed successfully: {hold_side} {symbol}")

                return result
            else:
                logger.error(f"Position close failed: {result}")
                log_to_file.error(f"Position close failed: {result}")

                return {"error": result}

        except Exception as e:
            logger.error(f"Error closing position: {e}")
            log_to_file.error(f"Error closing position: {e}")

            return {"error": str(e)}

    def get_positions(self, symbol: str = "BTCUSDT") -> Dict[str, Any]:
        """Get current positions"""
        timestamp = self.get_timestamp()

        request_path = "/api/v2/mix/position/all-position"
        params = {
            "symbol": symbol,
            "productType": "usdt-futures"
        }

        query_string = "&".join([f"{k}={v}" for k, v in params.items()])
        pre_hash = timestamp + "GET" + request_path + "?" + query_string
        signature = self.sign(pre_hash)

        headers = {
            'ACCESS-KEY': self.api_key,
            'ACCESS-SIGN': signature,
            'ACCESS-PASSPHRASE': self.passphrase,
            'ACCESS-TIMESTAMP': timestamp,
            'locale': 'en-US',
            'Content-Type': 'application/json'
        }

        try:
            response = requests.get(
                f"{self.base_url}{request_path}",
                headers=headers,
                params=params,
                timeout=10
            )
            result = response.json()

            if response.status_code == 200 and result.get('code') == '00000':
                return result
            else:
                logger.error(f"Get positions failed: {result}")
                return {"error": result}

        except Exception as e:
            logger.error(f"Error getting positions: {e}")
            return {"error": str(e)}


class KernelTradingBot:
    """Enhanced trading bot with optimized parameters"""

    def __init__(self, strategy: KernelTradingStrategy, data_provider: MarketDataProvider,
                 executor: BitgetTradeExecutor, position_size: float = 0.001):
        self.strategy = strategy
        self.data_provider = data_provider
        self.executor = executor
        self.position_size = position_size

        self.running = False
        self.last_signal_time = {}  # Track last signal time to prevent spam

    def _update_data(self):
        """Continuously update data_buffer with new 15-minute candles"""
        seconds_in_15_min = 15 * 60
        while self.running:
            try:
                now = time.time()
                seconds_until_next = seconds_in_15_min - (now % seconds_in_15_min)
                logger.info(f"Waiting {seconds_until_next + 4:.2f} seconds until next candle update")
                time.sleep(seconds_until_next + 10)  # Wait until just after the next 15m boundary

                # Fetch only the latest candles (e.g., last 1-2 to avoid overlap)
                new_data, timestamps = self.data_provider.fetch_historical_data(limit=200)
                if not new_data:
                    logger.warning("No new data fetched")
                    continue

                pd_data = pd.Series(timestamps)
                is_ordered = pd_data.is_monotonic_decreasing
                duplicates = pd_data.duplicated().any()

                if is_ordered and not duplicates:
                    print(
                        f"Updated data_buffer, total size: {len(self.strategy.data_buffer)}")
                    log_to_file.info(
                        f"Updated data_buffer, total size: {len(self.strategy.data_buffer)}")
                else:
                    print('WARNING: potential data overflow in Marketdata')
                    log_to_file.warning('potential data overflow in Marketdata identified')
                    log_to_file.warning('Marketdata is corrupted')

                self.strategy.data_buffer = new_data

                print(new_data)

            except Exception as e:
                logger.error(f"Error in _update_data: {e}")
                log_to_file.error(f"Error in _update_data: {e}")
                time.sleep(30)  # Wait before retrying on error


    def initialize(self):
        """Initialize the bot with more historical data for larger bandwidth"""
        logger.info("Initializing bot with historical data...")

        # Fetch more historical data for the larger bandwidth (90)
        historical_data, _ = self.data_provider.fetch_historical_data(limit=200)
        if not historical_data:
            logger.error("Failed to fetch historical data")
            return False

        self.strategy.data_buffer = historical_data

        logger.info(f"Loaded {len(historical_data)} historical data points")
        log_to_file.info(f"Loaded {len(historical_data)} historical data points")


        # Wait for initial indicators calculation
        indicators = self.strategy.calculate_indicators()
        if indicators is None:
            logger.warning("Not enough data for indicators yet, but continuing...")
        else:
            logger.info("Indicators initialized successfully")

        return True

    def run(self):
        """Run the optimized trading bot"""
        if not self.initialize():
            return

        self.running = True
        logger.info("Optimized Kernel trading bot started")
        logger.info(
            f"Parameters: bandwidth={self.strategy.bandwidth}, multipliers={self.strategy.multipliers}, sma_window={self.strategy.sma_window}")

        t_update_data = threading.Thread(target=self._update_data, daemon=True)
        t_update_data.start()


        while self.running:
            try:
                # Get current price and create market data
                current_price, high, low = self.data_provider.get_current_price()
                if current_price is None:
                    logger.warning("Failed to get current price")
                    time.sleep(5)
                    continue

                # Create current market data
                current_data = MarketData(
                    timestamp=time.time(),
                    open=current_price,
                    high=current_price,
                    low=current_price,
                    close=current_price,
                    volume=0.0
                )
                # Calculate indicators
                indicators = self.strategy.calculate_indicators()
                if indicators is None:
                    logger.info("Not enough data for indicators yet...")
                    time.sleep(30)  # Wait longer when indicators not ready
                    continue

                # Generate signals
                signals = self.strategy.generate_signals(current_price, high, low, indicators)

                # Execute signals with rate limiting
                for signal in signals:
                    signal_key = f"{signal['action']}_{signal.get('band', 'exit')}"
                    current_time = time.time()

                    # Rate limiting: don't execute same signal type within 5 minutes
                    if signal_key in self.last_signal_time:
                        if current_time - self.last_signal_time[signal_key] < 300:  # 5 minutes
                            continue

                    execution_details = self.strategy.execute_signal(signal, self.position_size)
                    self.last_signal_time[signal_key] = current_time

                    if execution_details:
                        # Execute on exchange
                        self._execute_on_exchange(execution_details)

                # Log status
                self._log_status(current_price, indicators)

                # Wait before next iteration (longer for 15m strategy)
                time.sleep(15)  # 60 seconds between checks for 15m timeframe

            except KeyboardInterrupt:
                logger.info("Bot stopped by user")
                break
            except Exception as e:
                logger.error(f"Error in main loop: {e}")
                time.sleep(30)

        self.running = False

    def _execute_on_exchange(self, details: Dict[str, Any]):
        """Execute trade on the exchange with better error handling"""
        try:
            if details['type'] in ['market_buy', 'market_sell']:
                side = 'buy' if details['type'] == 'market_buy' else 'sell'
                result = self.executor.execute_market_order(
                    side=side,
                    symbol=details['symbol'],
                    size=details['size']
                )

                if 'error' not in result and result.get('code') == '00000':
                    logger.info(f"Successfully executed {side} order: {details['size']} {details['symbol']}")
                else:
                    logger.error(f"Failed to execute order: {result}")

            elif details['type'] == 'close_position':
                result = self.executor.close_position(
                    symbol=details['symbol'],
                    hold_side=details['side']
                )

                if 'error' not in result and result.get('code') == '00000':
                    logger.info(f"Successfully closed {details['side']} position (band {details['band']})")
                else:
                    logger.error(f"Failed to close position: {result}")

        except Exception as e:
            logger.error(f"Error executing on exchange: {e}")

    def _log_status(self, current_price: float, indicators: Dict[str, Any]):
        """Enhanced status logging"""
        portfolio = self.strategy.get_portfolio_status()

        status = f"Price: ${current_price:.2f} | "
        status += f"SMA: ${indicators['sma']:.2f} | "
        status += f"Trend: ${indicators['trend']:.2f} | "
        status += f"Positions: {portfolio['open_positions']} | "
        status += f"Equity: ${portfolio['current_equity']:.2f} | "
        status += f"PnL: ${portfolio['total_pnl']:.2f} | "
        status += f"Unrealized: ${portfolio['unrealized_pnl']:.2f} | "
        status += f"Trades: {portfolio['total_trades']} | "
        status += f"Win Rate: {portfolio['win_rate']:.1f}% | "
        status += f"Sharpe: {portfolio['sharpe_ratio']:.3f}"

        global curr_price
        curr_price = current_price

        # Show envelope levels
        envelope_info = " | Bands: "
        for m in self.strategy.multipliers:
            envelope_info += f"{m}({indicators[f'lower_{m}']:.2f}-{indicators[f'upper_{m}']:.2f}) "

        print(f"\r{status}{envelope_info}", end="", flush=True)
        log_to_file.info(f"\r{status}{envelope_info}")

        # Log position status periodically
        if int(time.time()) % 300 == 0:  # Every 5 minutes
            logger.info("\n" + "=" * 50)
            logger.info(f"Portfolio Status: {portfolio}")
            logger.info("=" * 50)
            log_to_file.info("\n" + "=" * 50)
            log_to_file.info(f"Portfolio Status: {portfolio}")
            log_to_file.info("=" * 50)


    def stop(self):
        """Stop the bot"""
        self.running = False


# -------------------------
# Flask + Visualization
# -------------------------
import time as _time
from datetime import datetime
from threading import Thread, Event, Lock
from flask import Flask, render_template_string, jsonify

app = Flask(__name__)

market_data = pd.DataFrame()
data_lock = Lock()
stop_event = Event()

SYMBOL = "BTCUSDT"
INTERVAL = "15m"
LIMIT = 200

# Kernel envelope parameters (matching your trading bot dashboard)
BANDWIDTH = 9
MULTIPLIERS = [4, 7, 10, 13]
SMA_WINDOW = 90
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Live - {{ symbol }}</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body { background: #121212; color: white; margin: 0; font-family: sans-serif; }
        .header { background: #1e1e1e; padding: 1rem; }
        .header h1 { margin: 0; }
        .info { background: #2a2a2a; padding: 0.5rem 1rem; margin: 0; font-size: 14px; }
        #chart { height: 85vh; width: 100%; position: relative; }

        /* Price box styling */
        .price-box {
            position: absolute;
            right: 5px;
            background: #2a2a2a;
            border: 1px solid #555;
            border-radius: 2px;
            padding: 2px 6px;
            font-size: 11px;
            font-weight: bold;
            z-index: 1000;
            min-width: 50px;
            text-align: center;
            transition: top 0.1s ease;
            box-shadow: 0 1px 3px rgba(0,0,0,0.4);
            transform: translateY(-50%);
        }

        .price-box.bullish {
            background: #fff;
            color: #2a2a2a;
        }

        .price-box.bearish {
            background: #fff;
            color: #2a2a2a;
        }
    </style>
</head>
<body>
    <div class="header"><h1>Live - {{ symbol }}</h1></div>
    <div class="info">
    Bandwidth: {{ bandwidth }} | Multipliers: {{ multipliers }} | SMA Window: {{ sma_window }} | 
    <span style="color: #999993;">Upper Band 10</span> | 
    <span style="color: #999993;">Upper Band 8</span> | 
    <span style="color: #999993;">Upper Band 6</span> | 
    <span style="color: #999993;">Upper Band 4</span> | 
    <span style="color: #96ceb4;">Trend</span> | 
    <span style="color: #feca57;">SMA</span> |
    <span style="color: #999993;">Lower Band 4</span> | 
    <span style="color: #999993;">Lower Band 6</span> | 
    <span style="color: #999993;">Lower Band 8</span> | 
    <span style="color: #999993;">Lower Band 10</span>
    </div>
    <div id="chart">
        <div id="price-box" class="price-box" style="display: none;">
            <div id="current-price">0.00</div>
        </div>
    </div>

    <script>
        let chartDiv = null;
        let priceBox = null;
        let currentPrice = 0;
        let previousPrice = 0;

        function initializePriceBox() {
            priceBox = document.getElementById('price-box');
            chartDiv = document.getElementById('chart');
        }

        function updatePriceBox(price, yPosition) {
            if (!priceBox || !chartDiv) return;

            currentPrice = price;
            const priceElement = document.getElementById('current-price');
            priceElement.textContent = price.toFixed(2);

            // Position the price box vertically
            priceBox.style.top = `${yPosition}px`;
            priceBox.style.display = 'block';

            // Color based on price movement
            priceBox.classList.remove('bullish', 'bearish');
            if (currentPrice > previousPrice) {
                priceBox.classList.add('bullish');
            } else if (currentPrice < previousPrice) {
                priceBox.classList.add('bearish');
            }

            previousPrice = currentPrice;
        }

        function calculatePricePosition(price, plotlyElement) {
            // Get the actual plotly chart dimensions and y-axis range
            const plotlyDiv = plotlyElement || document.getElementById('chart').querySelector('.plotly');
            if (!plotlyDiv) return 50;

            const layout = plotlyElement.layout;
            const yaxis = layout.yaxis;

            // Get the actual y-axis range from plotly
            let yMin, yMax;
            if (yaxis.range) {
                yMin = yaxis.range[0];
                yMax = yaxis.range[1];
            } else {
                // Fallback to data range
                const candlestickTrace = plotlyElement._fullData ? plotlyElement._fullData[0] : null;
                if (candlestickTrace && candlestickTrace.low && candlestickTrace.high) {
                    yMin = Math.min(...candlestickTrace.low);
                    yMax = Math.max(...candlestickTrace.high);
                } else {
                    return 50;
                }
            }

            // Get plot area dimensions
            const plotArea = plotlyElement._fullLayout;
            if (!plotArea) return 50;

            const plotTop = plotArea.margin.t;
            const plotHeight = plotArea.height - plotArea.margin.t - plotArea.margin.b;

            // Calculate relative position (0 = top, 1 = bottom)
            const relativePosition = (yMax - price) / (yMax - yMin);

            // Convert to absolute pixel position
            const absolutePosition = plotTop + (relativePosition * plotHeight);

            return absolutePosition;
        }

        async function fetchChartData() {
            try {
                const res = await fetch('/api/chart-data');
                const data = await res.json();
                if (!data.timestamps || data.timestamps.length === 0) return;

                const traces = [];

                // Candlestick chart
                traces.push({
                    x: data.timestamps,
                    open: data.open,
                    high: data.high,
                    low: data.low,
                    close: data.close,
                    type: 'candlestick',
                    name: '{{ symbol }}',
                    increasing: {line: {color: '#eeeee4'}},
                    decreasing: {line: {color: '#999993'}}
                });

                // Trend line
                if (data.trend) {
                    traces.push({
                        x: data.timestamps,
                        y: data.trend,
                        type: 'scatter',
                        mode: 'lines',
                        name: 'Kernel Trend',
                        line: {color: '#FFFF73', width: 1}
                    });
                }

                // SMA line
                if (data.sma) {
                    traces.push({
                        x: data.timestamps,
                        y: data.sma,
                        type: 'scatter',
                        mode: 'lines',
                        name: 'SMA',
                        line: {color: '#feca57', width: 1}
                    });
                }

                // Band color matches decreasing candles
                const bandColor = '#999993';
                const mults = [4, 7, 10, 13];
                mults.forEach(mult => {
                    const ukey = `upper_${mult}`;
                    const lkey = `lower_${mult}`;
                    if (data[ukey]) {
                        traces.push({
                            x: data.timestamps,
                            y: data[ukey],
                            type: 'scatter',
                            mode: 'lines',
                            name: `Upper Band ${mult}`,
                            line: {color: bandColor, width: 1, dash: 'dash'}
                        });
                    }
                    if (data[lkey]) {
                        traces.push({
                            x: data.timestamps,
                            y: data[lkey],
                            type: 'scatter',
                            mode: 'lines',
                            name: `Lower Band ${mult}`,
                            line: {color: bandColor, width: 1, dash: 'dash'}
                        });
                    }
                });

                const layout = {
                    paper_bgcolor: '#121212',
                    plot_bgcolor: '#121212',
                    font: {color: 'white'},
                    xaxis: {
                        title: 'Time',
                        rangeslider: {visible: false},
                        showgrid: false,
                        gridcolor: 'rgba(255, 255, 255, 0.1)',
                        color: 'white'
                    },
                    yaxis: {
                        title: 'Price (USDT)',
                        showgrid: false,
                        gridcolor: 'rgba(255, 255, 255, 0.1)',
                        color: 'white'
                    },
                    legend: {
                        x: 0.02,
                        y: 0.98,
                        bgcolor: 'rgba(0,0,0,0.5)',
                        font: {size: 10}
                    },
                    margin: {l: 50, r: 80, t: 50, b: 50} // Increased right margin for price box
                };

                const config = {
                    responsive: true,
                    displayModeBar: true,
                    modeBarButtonsToRemove: ['pan2d', 'lasso2d', 'select2d']
                };

                await Plotly.newPlot('chart', traces, layout, config);

                // Update price box with curr_price from API
                if (data.curr_price !== undefined) {
                    // Wait for plotly to finish rendering
                    setTimeout(() => {
                        const plotElement = document.getElementById('chart');
                        if (plotElement && plotElement._fullLayout) {
                            const yPosition = calculatePricePosition(data.curr_price, plotElement);
                            updatePriceBox(data.curr_price, yPosition);
                        }
                    }, 100);
                }

            } catch (err) {
                console.error('Error fetching chart data:', err);
            }
        }

        // Handle window resize to reposition price box
        window.addEventListener('resize', () => {
            if (currentPrice > 0) {
                setTimeout(() => {
                    const plotElement = document.getElementById('chart');
                    if (plotElement && plotElement._fullLayout) {
                        const yPosition = calculatePricePosition(currentPrice, plotElement);
                        updatePriceBox(currentPrice, yPosition);
                    }
                }, 200);
            }
        });

        // Initialize when page loads
        document.addEventListener('DOMContentLoaded', () => {
            initializePriceBox();
            fetchChartData();
            setInterval(fetchChartData, 5000);
        });
    </script>
</body>
</html>
"""

# Global variables
curr_price = 0.0  # Initialize curr_price
market_data = pd.DataFrame()
envelope_data = pd.DataFrame()
data_lock = Lock()
stop_event = Event()


def get_binance_klines(symbol="BTCUSDT", interval="15m", limit=200):
    """Fetch klines data from Binance API"""
    global curr_price
    url = "https://api.binance.com/api/v3/klines"
    params = {
        "symbol": symbol,
        "interval": interval,  # Binance uses strings like '15m', '1h', '1d'
        "limit": limit
    }
    r = requests.get(url, params=params, timeout=10)
    r.raise_for_status()

    data = r.json()
    if not isinstance(data, list):
        raise ValueError(f"Unexpected response: {data}")

    market_data = []
    # NOTE: Binance returns data in chronological order (oldest first)
    for candle in data:
        market_data.append(MarketData(
            timestamp=float(candle[0]),
            open=float(candle[1]),
            high=float(candle[2]),
            low=float(candle[3]),
            close=float(candle[4]),
            volume=float(candle[5])
        ))

    curr_price = curr_price
    logger.info(f"Updated curr_price: {curr_price}")

    df = pd.DataFrame([md.__dict__ for md in market_data])
    # Convert timestamp to datetime and set as index
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('datetime', inplace=True)
    # Sort by index to ensure chronological order
    df.sort_index(inplace=True)
    return df


def calculate_kernel_indicators(df, bandwidth, multipliers, sma_window):
    """Calculate kernel envelopes and SMA indicators"""
    if len(df) < max(bandwidth, sma_window):
        logger.info(f"Not enough data for indicators: {len(df)} < {max(bandwidth, sma_window)}")
        return df, pd.DataFrame()

    try:
        # Ensure data is sorted chronologically
        df_sorted = df.sort_index()

        # Use the global curr_envelopes variable
        env = curr_envelopes
        # Validate envelope data structure
        if not env or 'trend' not in env:
            logger.error("Missing 'trend' in envelope results")
            return df_sorted, pd.DataFrame()

        # Create separate envelopes dataframe with just the last datapoint
        envs = pd.DataFrame()

        # Get the last value from trend
        trend_last = env['trend'][-1] if len(env['trend']) > 0 else np.nan
        envs['trend'] = [trend_last]

        # Extract trend values from global envelope data
        trend_values = np.array(env['trend'])

        # Handle length mismatch
        if len(trend_values) != len(df_sorted):
            logger.warning(f"Trend length mismatch: {len(trend_values)} vs {len(df_sorted)}")
            # Pad or truncate to match
            if len(trend_values) < len(df_sorted):
                trend_values = np.pad(trend_values, (0, len(df_sorted) - len(trend_values)),
                                      mode='constant', constant_values=np.nan)
            else:
                trend_values = trend_values[:len(df_sorted)]

        # Add trend to main dataframe
        df_sorted['trend'] = trend_values

        # Extract envelope bands from global data
        for m in multipliers:
            upper_key = f'upper_{m}'
            lower_key = f'lower_{m}'

            if upper_key in env and lower_key in env:
                upper_values = np.array(env[upper_key])
                lower_values = np.array(env[lower_key])

                # Ensure correct length for main dataframe
                if len(upper_values) != len(df_sorted):
                    if len(upper_values) < len(df_sorted):
                        upper_values_padded = np.pad(upper_values, (0, len(df_sorted) - len(upper_values)),
                                                     mode='constant', constant_values=np.nan)
                        lower_values_padded = np.pad(lower_values, (0, len(df_sorted) - len(lower_values)),
                                                     mode='constant', constant_values=np.nan)
                    else:
                        upper_values_padded = upper_values[:len(df_sorted)]
                        lower_values_padded = lower_values[:len(df_sorted)]
                else:
                    upper_values_padded = upper_values
                    lower_values_padded = lower_values

                # Add to main dataframe with adjusted length
                df_sorted[f'upper_{m}'] = upper_values_padded
                df_sorted[f'lower_{m}'] = lower_values_padded

                # Add only the last value to envelopes dataframe
                upper_last = env[upper_key][-1] if len(env[upper_key]) > 0 else np.nan
                lower_last = env[lower_key][-1] if len(env[lower_key]) > 0 else np.nan
                envs[f'upper_{m}'] = [upper_last]
                envs[f'lower_{m}'] = [lower_last]

            else:
                logger.warning(f"Missing envelope data for multiplier {m}")
                # Create placeholder columns with NaN in main df
                df_sorted[f'upper_{m}'] = np.nan
                df_sorted[f'lower_{m}'] = np.nan
                # Add NaN to envs dataframe
                envs[f'upper_{m}'] = [np.nan]
                envs[f'lower_{m}'] = [np.nan]

        # Calculate SMA
        df_sorted['sma'] = df_sorted['close'].rolling(window=sma_window).mean()

        # Remove rows with all NaN values (don't use dropna() as it removes too much)
        df_cleaned = df_sorted.copy()

        return df_cleaned, envs

    except Exception as e:
        logger.error(f"Error extracting kernel indicators: {e}")
        return df, pd.DataFrame()


def update_data():
    """Background thread to update market data"""
    global market_data, envelope_data, curr_price
    while not stop_event.is_set():
        try:
            df = get_binance_klines(SYMBOL, INTERVAL, LIMIT)
            df, envs = calculate_kernel_indicators(df, BANDWIDTH, MULTIPLIERS, SMA_WINDOW)

            with data_lock:
                market_data = df
                envelope_data = envs  # save envs separately
                # curr_price is already updated in get_binance_klines()

            logger.info(
                f"Updated data: {len(df)} candles, latest: {df.index[-1] if not df.empty else 'N/A'}, curr_price: {curr_price}")

        except Exception as e:
            logger.error(f"Error updating data: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")

        # Wait ~5 seconds with exit check
        for _ in range(50):
            if stop_event.is_set():
                break
            time.sleep(0.1)


@app.route("/")
def index():
    return render_template_string(
        HTML_TEMPLATE,
        symbol=SYMBOL,
        bandwidth=BANDWIDTH,
        multipliers=MULTIPLIERS,
        sma_window=SMA_WINDOW
    )


@app.route("/api/chart-data")
def api_chart():
    global curr_price

    with data_lock:
        if market_data.empty:
            return jsonify({})

        df = market_data.tail(LIMIT)

        result = {
            "timestamps": df.index.strftime("%Y-%m-%d %H:%M:%S").tolist(),
            "open": df["open"].tolist(),
            "high": df["high"].tolist(),
            "low": df["low"].tolist(),
            "close": df["close"].tolist(),
            "curr_price": curr_price  # Include curr_price in the response
        }

        # Use envelope_data (flat lines)
        if 'envelope_data' in globals() and not envelope_data.empty:
            n = len(df)
            for col in envelope_data.columns:
                val = float(envelope_data[col].iloc[-1]) if not pd.isna(envelope_data[col].iloc[-1]) else None
                if val is not None:
                    result[col] = [val] * n  # extend single value to full list for plotting

        return jsonify(result)


@app.route("/api/status")
def api_status():
    """API endpoint for current status"""
    global curr_price

    with data_lock:
        if market_data.empty:
            return jsonify({"status": "no_data"})

        latest = market_data.iloc[-1]

        status = {
            "symbol": SYMBOL,
            "latest_price": float(latest['close']),
            "curr_price": curr_price,  # Include curr_price
            "timestamp": latest.name.strftime("%Y-%m-%d %H:%M:%S"),
            "total_candles": len(market_data)
        }

        # Add indicator values if available
        status["trend"] = float(latest['trend']) if 'trend' in latest and not pd.isna(latest['trend']) else None
        status["sma"] = float(latest['sma']) if 'sma' in latest and not pd.isna(latest['sma']) else None

        # Add band levels with validation
        for m in MULTIPLIERS:
            upper_key = f"upper_{m}"
            lower_key = f"lower_{m}"

            upper_val = float(latest[upper_key]) if upper_key in latest and not pd.isna(latest[upper_key]) else None
            lower_val = float(latest[lower_key]) if lower_key in latest and not pd.isna(latest[lower_key]) else None

            # Validate band relationship
            if upper_val is not None and lower_val is not None and upper_val < lower_val:
                logger.warning(f"Inverted bands detected in status: upper={upper_val}, lower={lower_val}")

            status[upper_key] = upper_val
            status[lower_key] = lower_val

        return status


@app.route("/api/debug")
def api_debug():
    """Debug endpoint to check band calculations"""
    global curr_price

    with data_lock:
        if market_data.empty:
            return jsonify({"status": "no_data"})

        df = market_data.tail(20)  # Last 20 candles for debugging

        debug_info = {
            "data_shape": df.shape,
            "columns": df.columns.tolist(),
            "curr_price": curr_price,  # Include curr_price in debug
            "latest_values": {}
        }

        if not df.empty:
            latest = df.iloc[-1]
            for col in df.columns:
                debug_info["latest_values"][col] = float(latest[col]) if not pd.isna(latest[col]) else None

            # Check band relationships
            debug_info["band_checks"] = {}
            for m in MULTIPLIERS:
                upper_key = f"upper_{m}"
                lower_key = f"lower_{m}"

                if upper_key in df.columns and lower_key in df.columns:
                    upper_vals = df[upper_key].dropna()
                    lower_vals = df[lower_key].dropna()
                    trend_vals = df['trend'].dropna() if 'trend' in df.columns else None

                    debug_info["band_checks"][f"multiplier_{m}"] = {
                        "upper_mean": float(upper_vals.mean()) if not upper_vals.empty else None,
                        "lower_mean": float(lower_vals.mean()) if not lower_vals.empty else None,
                        "trend_mean": float(
                            trend_vals.mean()) if trend_vals is not None and not trend_vals.empty else None,
                        "inverted_count": sum(1 for u, l in zip(upper_vals, lower_vals) if u < l)
                    }

        return jsonify(debug_info)


def _init_chart():
    """Start the Flask application with background data updates"""
    print("🚀 Starting Kernel Envelope Visualization...")
    print(f"📊 Symbol: {SYMBOL}")
    print(f"🔧 Bandwidth: {BANDWIDTH}, Multipliers: {MULTIPLIERS}, SMA Window: {SMA_WINDOW}")
    print(f"🌐 Dashboard will be available at: http://localhost:5001")
    print(f"🔍 Debug endpoint available at: http://localhost:5001/api/debug")

    # Start background data update thread
    data_thread = Thread(target=update_data, daemon=True)
    data_thread.start()

    try:
        app.run(host="0.0.0.0", port=5001, debug=False)
    except KeyboardInterrupt:
        print("\n🛑 Shutting down...")
        stop_event.set()


def main():
    """Main function with optimized parameters from grid search"""
    # Strategy params
    strategy = KernelTradingStrategy(
        bandwidth=9,
        multipliers=(4, 7, 10, 13),
        sma_window=90,
        commission_rate=0.0006
    )

    # Initialize data provider
    data_provider = MarketDataProvider("BTCUSDT")

    # Initialize trade executor with API credentials from environment variables
    executor = BitgetTradeExecutor(
        api_key="api_key",
        api_secret="api_secret",
        passphrase="passphrase"
    )

    # Create and run the bot with smaller position size for safety
    bot = KernelTradingBot(
        strategy=strategy,
        data_provider=data_provider,
        executor=executor,
        position_size=0.0001  # Conservative position size
    )

    try:
        t_bot = threading.Thread(target=bot.run, daemon=True)
        t_ui = threading.Thread(target=_init_chart, daemon=True)
        t_bot.start()
        t_ui.start()
        # Keep main thread alive
        while t_bot.is_alive() and t_ui.is_alive():
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        bot.stop()
        log_to_file.info("Stopped")
        stop_event.set()


if __name__ == "__main__":
    main()


