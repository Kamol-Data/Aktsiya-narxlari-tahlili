"""
Aktsiya Narxlari Tahlili - Pandas bilan Data Analitika Loyihasi
================================================================
Bu loyiha pandas yordamida aktsiya ma'lumotlarini tahlil qilishni ko'rsatadi.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1-QISM: MA'LUMOTLAR YARATISH (amalda yfinance ishlatiladi)
# ============================================================

def generate_stock_data(ticker: str, days: int = 365, base_price: float = 150.0) -> pd.DataFrame:
    """
    Sintetik aktsiya ma'lumotlari yaratadi.
    Amaliy loyihada: yfinance.download(ticker, period='1y') ishlatiladi
    """
    np.random.seed(hash(ticker) % 2**32)
    dates = pd.bdate_range(end=datetime.today(), periods=days)  # faqat ish kunlari
    
    # Narx harakati simulyatsiyasi (Geometric Brownian Motion)
    returns = np.random.normal(loc=0.0005, scale=0.015, size=days)
    price = base_price * np.cumprod(1 + returns)
    
    # Open, High, Low, Close, Volume ustunlari
    df = pd.DataFrame({
        'Date': dates,
        'Open':  price * np.random.uniform(0.99, 1.01, days),
        'High':  price * np.random.uniform(1.00, 1.02, days),
        'Low':   price * np.random.uniform(0.98, 1.00, days),
        'Close': price,
        'Volume': np.random.randint(10_000_000, 80_000_000, days)
    })
    df.set_index('Date', inplace=True)
    return df.round(2)


# ============================================================
# 2-QISM: ASOSIY TAHLIL FUNKSIYALARI
# ============================================================

def calculate_moving_averages(df: pd.DataFrame) -> pd.DataFrame:
    """Harakatlanuvchi o'rtachalarni hisoblaydi."""
    df = df.copy()
    df['MA_20']  = df['Close'].rolling(window=20).mean()   # 20 kunlik
    df['MA_50']  = df['Close'].rolling(window=50).mean()   # 50 kunlik
    df['MA_200'] = df['Close'].rolling(window=200).mean()  # 200 kunlik
    return df


def calculate_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """RSI (Relative Strength Index) hisoblaydi."""
    df = df.copy()
    delta = df['Close'].diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    
    rs = avg_gain / avg_loss
    df['RSI'] = 100 - (100 / (1 + rs))
    return df


def calculate_bollinger_bands(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Bollinger Bandlarini hisoblaydi."""
    df = df.copy()
    df['BB_Middle'] = df['Close'].rolling(window=window).mean()
    std = df['Close'].rolling(window=window).std()
    df['BB_Upper'] = df['BB_Middle'] + (std * 2)
    df['BB_Lower'] = df['BB_Middle'] - (std * 2)
    return df


def calculate_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Daromadlarni hisoblaydi."""
    df = df.copy()
    df['Daily_Return']    = df['Close'].pct_change() * 100
    df['Cumulative_Return'] = (1 + df['Close'].pct_change()).cumprod() - 1
    return df


# ============================================================
# 3-QISM: STATISTIK HISOBOT
# ============================================================

def print_statistics(df: pd.DataFrame, ticker: str):
    """Asosiy statistikani chop etadi."""
    returns = df['Close'].pct_change().dropna()
    
    print(f"\n{'='*50}")
    print(f"  {ticker} AKTSIYASI - TAHLIL HISOBOTI")
    print(f"{'='*50}")
    print(f"Davr          : {df.index[0].date()} — {df.index[-1].date()}")
    print(f"Savdo kunlari : {len(df)} kun")
    print(f"\n📊 NARX KO'RSATKICHLARI")
    print(f"  Joriy narx  : ${df['Close'].iloc[-1]:.2f}")
    print(f"  Maksimum    : ${df['High'].max():.2f}")
    print(f"  Minimum     : ${df['Low'].min():.2f}")
    print(f"  O'rtacha    : ${df['Close'].mean():.2f}")
    print(f"\n📈 DAROMAD KO'RSATKICHLARI")
    total_ret = (df['Close'].iloc[-1] / df['Close'].iloc[0] - 1) * 100
    print(f"  Jami daromad : {total_ret:+.2f}%")
    print(f"  O'rtacha kun. : {returns.mean()*100:+.4f}%")
    print(f"  Volatillik   : {returns.std()*100:.4f}%")
    
    # Sharpe koeffitsienti (risk-free rate = 4%)
    sharpe = (returns.mean() - 0.04/252) / returns.std() * np.sqrt(252)
    print(f"  Sharpe ratio : {sharpe:.2f}")
    
    print(f"\n📉 RISKLAR")
    var_95 = np.percentile(returns, 5) * 100
    print(f"  VaR (95%)   : {var_95:.2f}%")
    print(f"  Max yo'qotish: {returns.min()*100:.2f}%")
    print(f"  Max daromad  : {returns.max()*100:.2f}%")
    
    if 'RSI' in df.columns:
        rsi_now = df['RSI'].iloc[-1]
        signal = "⚠️ Haddan ortiq sotib olingan" if rsi_now > 70 else ("⚠️ Haddan ortiq sotilgan" if rsi_now < 30 else "✅ Normal")
        print(f"\n📡 SIGNAL")
        print(f"  RSI ({rsi_now:.1f}) : {signal}")
    print(f"{'='*50}\n")


# ============================================================
# 4-QISM: VIZUALIZATSIYA
# ============================================================

def plot_analysis(df: pd.DataFrame, ticker: str):
    """4 panelli tahlil grafigi."""
    fig, axes = plt.subplots(4, 1, figsize=(14, 16), facecolor='#0f0f0f')
    fig.suptitle(f'{ticker} Aktsiya Tahlili', fontsize=16, color='white', fontweight='bold', y=0.98)
    
    colors = {'price': '#4fc3f7', 'ma20': '#ff8a65', 'ma50': '#a5d6a7',
              'bb': '#b39ddb', 'vol': '#4db6ac', 'rsi': '#f48fb1', 'ret': '#80cbc4'}
    
    last_90 = df.iloc[-90:]  # Oxirgi 90 kun ko'rsatiladi
    
    # Panel 1: Narx + Moving Averages + Bollinger Bands
    ax1 = axes[0]
    ax1.set_facecolor('#1a1a2e')
    ax1.plot(last_90.index, last_90['Close'], color=colors['price'], linewidth=1.5, label='Narx')
    if 'MA_20' in last_90: ax1.plot(last_90.index, last_90['MA_20'], color=colors['ma20'], linewidth=1, linestyle='--', label='MA 20')
    if 'MA_50' in last_90: ax1.plot(last_90.index, last_90['MA_50'], color=colors['ma50'], linewidth=1, linestyle='--', label='MA 50')
    if 'BB_Upper' in last_90:
        ax1.fill_between(last_90.index, last_90['BB_Lower'], last_90['BB_Upper'],
                         alpha=0.1, color=colors['bb'], label='Bollinger Bands')
    ax1.set_title('Narx va Ko\'rsatkichlar', color='white', fontsize=11)
    ax1.legend(loc='upper left', fontsize=8)
    ax1.tick_params(colors='#888888')
    ax1.grid(alpha=0.1, color='white')
    for spine in ax1.spines.values(): spine.set_edgecolor('#333')

    # Panel 2: Savdo hajmi
    ax2 = axes[1]
    ax2.set_facecolor('#1a1a2e')
    bar_colors = [colors['ret'] if r >= 0 else '#ef5350' for r in last_90['Close'].diff()]
    ax2.bar(last_90.index, last_90['Volume'] / 1e6, color=bar_colors, alpha=0.7)
    ax2.set_title('Savdo Hajmi (mln)', color='white', fontsize=11)
    ax2.tick_params(colors='#888888')
    ax2.grid(alpha=0.1, color='white')
    for spine in ax2.spines.values(): spine.set_edgecolor('#333')

    # Panel 3: RSI
    ax3 = axes[2]
    ax3.set_facecolor('#1a1a2e')
    if 'RSI' in last_90:
        ax3.plot(last_90.index, last_90['RSI'], color=colors['rsi'], linewidth=1.5)
        ax3.axhline(70, color='#ef5350', linestyle='--', alpha=0.5, linewidth=0.8)
        ax3.axhline(30, color=colors['ret'], linestyle='--', alpha=0.5, linewidth=0.8)
        ax3.fill_between(last_90.index, 30, 70, alpha=0.05, color='white')
        ax3.set_ylim(0, 100)
    ax3.set_title('RSI (14 kun)', color='white', fontsize=11)
    ax3.tick_params(colors='#888888')
    ax3.grid(alpha=0.1, color='white')
    for spine in ax3.spines.values(): spine.set_edgecolor('#333')

    # Panel 4: Kumulyativ daromad
    ax4 = axes[3]
    ax4.set_facecolor('#1a1a2e')
    if 'Cumulative_Return' in df:
        cum = df['Cumulative_Return'] * 100
        ax4.fill_between(df.index, 0, cum, where=cum >= 0, alpha=0.4, color=colors['ret'])
        ax4.fill_between(df.index, 0, cum, where=cum < 0, alpha=0.4, color='#ef5350')
        ax4.plot(df.index, cum, color=colors['ret'], linewidth=1)
        ax4.axhline(0, color='white', linewidth=0.5, alpha=0.3)
    ax4.set_title('Kumulyativ Daromad (%)', color='white', fontsize=11)
    ax4.tick_params(colors='#888888')
    ax4.grid(alpha=0.1, color='white')
    for spine in ax4.spines.values(): spine.set_edgecolor('#333')

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig('/mnt/user-data/outputs/stock_analysis.png', dpi=150, bbox_inches='tight', facecolor='#0f0f0f')
    print("✅ Grafik saqlandi: stock_analysis.png")
    plt.close()


# ============================================================
# 5-QISM: PORTFEL TAHLILI
# ============================================================

def portfolio_analysis(stocks: dict) -> pd.DataFrame:
    """
    Bir nechta aksiyadan iborat portfelni tahlil qiladi.
    stocks = {'AAPL': 0.4, 'MSFT': 0.35, 'GOOGL': 0.25}  # og'irliklar
    """
    all_returns = {}
    for ticker, weight in stocks.items():
        base = {'AAPL': 178, 'MSFT': 415, 'GOOGL': 175, 'AMZN': 185}.get(ticker, 100)
        df = generate_stock_data(ticker, days=252, base_price=base)
        all_returns[ticker] = df['Close'].pct_change().dropna()
    
    returns_df = pd.DataFrame(all_returns)
    
    # Portfel daromadi
    weights = np.array(list(stocks.values()))
    portfolio_return = (returns_df * weights).sum(axis=1)
    
    print("\n📊 PORTFEL TAHLILI")
    print("-" * 40)
    header = f"{'Aksiya':<8} {'Ogirlik':>8} {'Yillik Daromad':>16} {'Volatillik':>12}"
    print(header)
    print("-" * 40)
    for ticker in stocks:
        r = returns_df[ticker]
        ann_ret = r.mean() * 252 * 100
        ann_vol = r.std() * np.sqrt(252) * 100
        print(f"{ticker:<8} {stocks[ticker]:>7.0%} {ann_ret:>+15.2f}% {ann_vol:>11.2f}%")
    
    print("-" * 40)
    port_ann = portfolio_return.mean() * 252 * 100
    port_vol = portfolio_return.std() * np.sqrt(252) * 100
    sharpe = port_ann / port_vol
    print(f"{'PORTFEL':<8} {'100%':>8} {port_ann:>+15.2f}% {port_vol:>11.2f}%")
    print(f"\n  Sharpe Ratio: {sharpe:.2f}")
    
    # Korrelyatsiya matritsasi
    print("\n📐 KORRELYATSIYA MATRITSASI")
    print(returns_df.corr().round(3).to_string())
    return returns_df


# ============================================================
# ASOSIY DASTUR
# ============================================================

if __name__ == "__main__":
    
    # --- Bitta aksiya tahlili ---
    TICKER = "AAPL"
    BASE_PRICE = 178.0

    print(f"\n🔄 {TICKER} ma'lumotlari yuklanmoqda...")
    df = generate_stock_data(TICKER, days=365, base_price=BASE_PRICE)
    
    # Barcha indikatorlarni hisoblash
    df = calculate_moving_averages(df)
    df = calculate_rsi(df)
    df = calculate_bollinger_bands(df)
    df = calculate_returns(df)
    
    # Statistika
    print_statistics(df, TICKER)
    
    # Grafik
    print("📊 Grafik chizilmoqda...")
    plot_analysis(df, TICKER)
    
    # CSV saqlash
    df.round(4).to_csv('/mnt/user-data/outputs/stock_data.csv')
    print("✅ Ma'lumotlar saqlandi: stock_data.csv")
    
    # --- Portfel tahlili ---
    portfolio = {'AAPL': 0.40, 'MSFT': 0.35, 'GOOGL': 0.25}
    portfolio_analysis(portfolio)
    
    print("\n✅ Tahlil tugadi!")

    # ============================================================
    # BONUS: AMALIY FOYDALANISH (yfinance bilan)
    # ============================================================
    # pip install yfinance
    #
    # import yfinance as yf
    # df = yf.download("AAPL", period="1y", auto_adjust=True)
    # df.columns = ['Close', 'High', 'Low', 'Open', 'Volume']
    #
    # Shundan keyin yuqoridagi barcha funksiyalar ishlaydi!
