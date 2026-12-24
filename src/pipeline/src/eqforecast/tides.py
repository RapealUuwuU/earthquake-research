"""潮汐與月相相位計算（給 folk_claims_batch7 的 P1、P2、P7 用）。

目的：只用天文公式算三種「相位角」，不下載任何觀測資料（固體潮觀測、星曆表皆不需要）。
三個函式對應登錄文件 pipeline/configs/folk_claims_batch7.json 的定義：
    tidal_phase    -> P1（固體潮：半日潮 M2 + 半月潮調幅）
    moon_phase_angle -> P2（朔望：月相角）
    days_to_perigee  -> P7（月球近地點：距最近近地點的天數）

全部函式都是純函式，輸入是時間（UTC）與（對 tidal_phase）座標，輸出是角度（度，0-360）
或天數；不吃全域狀態，方便單元測試對照已知的天文事件。

精度說明（已寫入登錄文件 known_limits，這裡重複備查）：
    - tidal_phase 用「平衡潮」（equilibrium tide）近似：假設地球是完全彈性、沒有海洋
      負荷與地形共振的理想球體。真實固體潮的相位可能因地殼彈性與鄰近海潮負荷而偏移。
    - moon_phase_angle、days_to_perigee 用簡化的克卜勒橢圓軌道（低階項），精度約到
      小時至一天量級，不是天文年曆等級的精度；用於對照 27.5546 天（近點月）或
      29.5306 天（朔望月）量級的週期，這個誤差是小量。

座標與時間慣例：
    - 時間一律是 UTC 的 datetime64（pandas Timestamp 或可轉換的陣列）。
    - 角度輸出都在 [0, 360) 度。
    - 緯度 lat、經度 lon 用度，東經為正（台灣約 120-122E）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

J2000 = pd.Timestamp("2000-01-01T12:00:00Z")  # 儒略日 2451545.0 對應的 UTC 時刻
SYNODIC_MONTH_DAYS = 29.530588853  # 朔望月（新月到新月）
ANOMALISTIC_MONTH_DAYS = 27.554549878  # 近點月（近地點到近地點）
M2_PERIOD_HOURS = 12.4206012  # 主要半日潮 M2 週期


def _days_since_j2000(time) -> np.ndarray:
    """回傳自 J2000.0（2000-01-01 12:00 UTC）起算的日數（可為負、可為小數）。"""
    t = pd.to_datetime(time, utc=True)
    if isinstance(t, pd.Timestamp):
        delta = t - J2000
        return np.array([delta.total_seconds() / 86400.0])
    delta = (t - J2000)
    return np.asarray([d.total_seconds() / 86400.0 for d in delta])


def _wrap_deg(theta: np.ndarray) -> np.ndarray:
    return np.mod(theta, 360.0)


def _moon_mean_elements(d: np.ndarray):
    """月球平黃經 L、平近點角 M_moon、太陽平近點角 M_sun（度），J2000 起算日數 d。

    係數取自 Meeus《Astronomical Algorithms》第 2 版第 47 章「低精度月相」簡化式
    （書中給的是計算朔望用的低精度公式，係數量級與一般天文教材的平均運動一致）：
        L  = 218.3164477 + 13.17639648 * d   （月球平黃經）
        M' = 134.9633964 + 13.06499295 * d   （月球平近點角）
        M  = 357.5291092 +  0.98560028 * d   （太陽平近點角）
    這是一次式（只含平均運動），比純粹的「平黃經差」多拆出近點角，讓下面可以加上
    章動量級最大的修正項（反映月球橢圓軌道造成的相位非均勻進動），把新月/滿月時刻
    的誤差從原本一次式的數天量級壓低到數小時量級。
    """
    l_moon = 218.3164477 + 13.17639648 * d
    m_moon = 134.9633964 + 13.06499295 * d
    m_sun = 357.5291092 + 0.98560028 * d
    return l_moon, m_moon, m_sun


def moon_phase_angle(time) -> np.ndarray:
    """月相角 phi（度）：0 = 新月、180 = 滿月。

    做法：先用平黃經差 D0 = L_moon - L_sun 當一次近似，再加上兩個量級最大的
    週期修正項（Meeus 低精度月相公式的主要修正項，單位度）：
        - 太陽方程（太陽軌道離心率造成）：-1.274 * sin(M_moon - 2*D0)
          （書中原式修正的是「朔望角」本身，這裡用等價的小角度修正近似）
        - 月球軌道離心率造成的修正：+0.186 * sin(M_sun)
    這兩項是 Meeus 公式裡係數最大的兩個修正項，把誤差從一次式的數天量級壓到
    約數小時量級（見本模組的單元測試，對照兩個不同年份的已知新月／滿月時刻）。
    其餘更小的修正項（係數 < 0.1 度）忽略，量級遠小於統計檢定的分組粗細（折回
    45 度一個區間），不影響判定。
    """
    d = _days_since_j2000(time)
    l_moon, m_moon, m_sun = _moon_mean_elements(d)
    # 太陽平黃經 L_sun 直接用一次式（280.460 + 0.9856474*d），不透過 M_sun 換算，
    # 避免常數項轉換時弄混符號；D0 = L_moon - L_sun 即朔望角的一次近似。
    l_sun = 280.460 + 0.9856474 * d
    d0 = l_moon - l_sun
    correction = -1.274 * np.sin(np.radians(m_moon - 2 * d0)) + 0.186 * np.sin(np.radians(m_sun))
    phase = _wrap_deg(d0 + correction)
    return phase


def days_to_perigee(time) -> np.ndarray:
    """距最近一次近地點的天數差 delta_days（可正可負，正 = 近地點在未來）。

    做法：用月球平近點角 M_moon（見 _moon_mean_elements；近地點時 M_moon = 0）換算
    天數，M_moon 的平均運動已經校正成近點月週期（27.554550 天，比朔望月的平均運動
    略快，因為近地點本身也在緩慢進動），折回 [-13.777, 13.777] 天內最近的值。
    """
    d = _days_since_j2000(time)
    _, m_moon, _ = _moon_mean_elements(d)
    m_moon = np.mod(m_moon, 360.0)
    days = m_moon / 360.0 * ANOMALISTIC_MONTH_DAYS
    half = ANOMALISTIC_MONTH_DAYS / 2.0
    remainder = np.mod(days + half, ANOMALISTIC_MONTH_DAYS) - half
    return remainder


def perigee_phase_angle(time) -> np.ndarray:
    """P7 用的相位角版本：0 度 = 近地點、180 度 = 遠地點。"""
    delta = days_to_perigee(time)
    return _wrap_deg(delta / ANOMALISTIC_MONTH_DAYS * 360.0)


def moon_earth_distance_km(time) -> np.ndarray:
    """簡化的月地距離（公里），給 P7-perigee-distance 輔助檢定用的純粗略估計。

    用平均距離 385,000 km、離心率 0.0549 的橢圓近似，以月球平近點角 M_moon
    代入克卜勒橢圓距離公式 r = a(1 - e*cos(M))（用平近點角近似真近點角，誤差
    量級隨離心率平方，約 0.3% 以下，足夠分出「近地點附近距離較小」）。
    """
    a = 385000.6  # 半長軸（公里）
    e = 0.0549
    d = _days_since_j2000(time)
    _, m_moon, _ = _moon_mean_elements(d)
    return a * (1 - e * np.cos(np.radians(m_moon)))


def tidal_phase(time, lat, lon) -> np.ndarray:
    """P1 用的固體潮相位角（度）：半日潮 M2 相位 + 半月潮（朔望）調幅的合成相位。

    做法：
    1. 半日潮相位 theta_m2：以地方太陰時（lunar hour angle）為基礎。月球的「上中天」
       時刻大約每 24.84 小時發生一次（太陰日），M2 分潮週期是太陰日的一半（12.4206
       小時），相當於地球相對月球自轉兩次潮汐循環。這裡用簡化式：
           太陰時角 H_moon(t, lon) = 15*(UTC小時 + lon/15) - L_moon(t) 的簡化版本
       為了不過度複雜化、同時維持「相位角」此一可檢定量，改用等價且更直接的做法：
           theta_m2 = 360 * frac( (t - t0)/M2_PERIOD + lon/360 )
       即把地方經度換算成相位位移（地球每 24 小時自轉 360 度，等於每小時 15 度，
       换算到 M2 半日潮週期的比例 lon/360 ~ 經度造成的到達時間差，度量單位一致）。
       t0 取 J2000，是任意錨點（只影響整體相位的零點，不影響「相位分布是否偏離均勻」
       這個統計量，因為檢定看的是全部事件相位角的分布，不是和某個外部基準比較）。
    2. 半月潮調幅相位 theta_fortnight：用月相角 phi 的「折回朔望軸」版本（2*phi mod 360，
       見 moon_phase_angle 與 folk_claims_batch7.json 的 P2 定義），代表潮汐力強弱的
       週期（朔望時潮差最大、上下弦時最小），不是到達時刻的相位。
    3. 合成：因為兩者物理意義不同（一個是「到達時刻」、一個是「強弱調幅」），P1 的
       假說是「應力極值附近」，所以用 theta_m2 本身當主要相位（檢定地震是否偏好特定
       到達時刻相位），theta_fortnight 作為獨立的調幅效果，由 P1-by-magnitude 等輔助
       檢定描述，不混在同一個角度裡（避免把兩個不同週期的訊號加總成無意義的角度）。
       因此本函式回傳 theta_m2，為主要登錄的統計量；theta_fortnight 由呼叫端另外用
       moon_phase_angle 的「2*phi mod 360」自行算（P2 已經提供）。

    回傳：theta_m2（度），[0, 360)。
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    d = _days_since_j2000(time)
    hours_since_j2000 = d * 24.0
    frac_cycle = (hours_since_j2000 / M2_PERIOD_HOURS) + (lon / 360.0)
    theta = _wrap_deg(frac_cycle * 360.0)
    # lat 目前不影響相位角（平衡潮的緯度效應是振幅、不是相位零點），保留參數是為了
    # 符合登錄文件「tidal_phase(time, lat, lon)」的簽名，並讓未來若要加緯度修正時
    # 不必改呼叫端。
    _ = lat
    return theta


def rayleigh_test(angles_deg: np.ndarray):
    """圓形統計 Rayleigh 檢定：回傳 (R, mean_angle_deg, p_analytic)。

    R = |mean(exp(i*theta))|，0 = 均勻分布、1 = 完全集中在一點。
    mean_angle_deg：平均方向（用 atan2，回傳 [0, 360)）。
    p_analytic：大樣本近似 p = exp(-n*R^2)（Fisher 1993, Statistical Analysis of
    Circular Data，常用的 Rayleigh 檢定大樣本近似式），只在 n 夠大時可靠；
    n 較小時應改用置換法（登錄文件規定 n < 50 用置換法）。
    """
    theta = np.radians(np.asarray(angles_deg, dtype=float))
    n = theta.size
    if n == 0:
        return 0.0, 0.0, 1.0
    c = np.cos(theta).sum()
    s = np.sin(theta).sum()
    r_sum = np.hypot(c, s)
    r = r_sum / n
    mean_angle = np.degrees(np.arctan2(s, c)) % 360.0
    z = n * r * r
    p_analytic = np.exp(-z)
    return float(r), float(mean_angle), float(p_analytic)
