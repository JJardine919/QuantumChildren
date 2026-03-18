//+------------------------------------------------------------------+
//|                                                   ShadowGate.mq5 |
//|                           Octonion Jordan-Shadow Decomposition EA |
//|                                           QuantumChildren / NSTE  |
//+------------------------------------------------------------------+
#property copyright "QuantumChildren"
#property link      ""
#property version   "1.00"
#property description "Shadow Decomposition Exit Logic via Octonion Jordan Product"
#property description "Detects trend geometric integrity collapse and exits before damage."
#property strict

#include <Trade\Trade.mqh>

//--- Input Parameters
input double InpConfidenceThresh = 0.55;    // Min confidence to enter
input double InpShadowExitFast  = 1.0;      // Shadow ratio for fast exit
input double InpShadowExitSlow  = 0.8;      // Shadow ratio for slow decay exit
input int    InpSlowDecayBars   = 5;        // Bars above slow threshold to exit
input int    InpLookback        = 100;      // Z-score lookback period
input double InpMaxLossDollars  = 1.0;      // Max loss per trade in dollars (SACRED)
input double InpRiskReward      = 2.0;      // TP:SL ratio
input int    InpMagicNumber     = 24;       // Magic number
input int    InpSLPoints        = 500;      // SL distance in points (50 pips)

//--- Octonion structure: 8 components (e0..e7)
struct Octonion
{
   double c[8];

   void Zero()
   {
      ArrayInitialize(c, 0.0);
   }
};

//--- Fano plane triples: (i, j, k) means ei*ej = +ek, ej*ei = -ek
//    7 triples defining the standard octonion multiplication
const int FANO_TRIPLES[7][3] =
{
   {1, 2, 3},
   {1, 4, 5},
   {2, 4, 6},
   {3, 4, 7},
   {1, 6, 7},
   {2, 5, 7},
   {3, 5, 6}
};

//--- Precomputed multiplication table: mult[i][j] = {sign, index}
//    ei * ej = sign * e_index
//    Built from Fano triples at init
int g_mult_sign[8][8];
int g_mult_idx[8][8];

//--- Rolling shadow ratio buffer
#define SHADOW_HISTORY_SIZE 10
double g_shadowHistory[SHADOW_HISTORY_SIZE];
int    g_shadowCount = 0;
int    g_shadowWritePos = 0;

//--- State
CTrade g_trade;
datetime g_lastBarTime = 0;
string g_lastExitReason = "None";

//+------------------------------------------------------------------+
//| Build the full 8x8 octonion multiplication table from Fano plane |
//+------------------------------------------------------------------+
void BuildMultiplicationTable()
{
   //--- Initialize: e0 is identity
   for(int i = 0; i < 8; i++)
   {
      for(int j = 0; j < 8; j++)
      {
         g_mult_sign[i][j] = 0;
         g_mult_idx[i][j]  = 0;
      }
   }

   //--- e0 * ei = ei, ei * e0 = ei
   for(int i = 0; i < 8; i++)
   {
      g_mult_sign[0][i] = 1;
      g_mult_idx[0][i]  = i;
      g_mult_sign[i][0] = 1;
      g_mult_idx[i][0]  = i;
   }

   //--- ei * ei = -e0 for i >= 1
   for(int i = 1; i < 8; i++)
   {
      g_mult_sign[i][i] = -1;
      g_mult_idx[i][i]  = 0;
   }

   //--- From Fano triples: (i,j,k) => ei*ej=+ek, ej*ei=-ek
   //    Also: ej*ek=+ei, ek*ej=-ei
   //    Also: ek*ei=+ej, ei*ek=-ej
   for(int t = 0; t < 7; t++)
   {
      int i = FANO_TRIPLES[t][0];
      int j = FANO_TRIPLES[t][1];
      int k = FANO_TRIPLES[t][2];

      // ei * ej = +ek
      g_mult_sign[i][j] = 1;
      g_mult_idx[i][j]  = k;
      // ej * ei = -ek
      g_mult_sign[j][i] = -1;
      g_mult_idx[j][i]  = k;

      // ej * ek = +ei
      g_mult_sign[j][k] = 1;
      g_mult_idx[j][k]  = i;
      // ek * ej = -ei
      g_mult_sign[k][j] = -1;
      g_mult_idx[k][j]  = i;

      // ek * ei = +ej
      g_mult_sign[k][i] = 1;
      g_mult_idx[k][i]  = j;
      // ei * ek = -ej
      g_mult_sign[i][k] = -1;
      g_mult_idx[i][k]  = j;
   }
}

//+------------------------------------------------------------------+
//| Multiply two octonions: result = A * B                           |
//| Full 8D non-associative multiplication via Cayley table          |
//+------------------------------------------------------------------+
Octonion OctonionMultiply(const Octonion &A, const Octonion &B)
{
   Octonion result;
   result.Zero();

   //--- Distribute: (sum_i a_i * e_i) * (sum_j b_j * e_j)
   //    = sum_{i,j} a_i * b_j * (e_i * e_j)
   for(int i = 0; i < 8; i++)
   {
      if(A.c[i] == 0.0) continue;
      for(int j = 0; j < 8; j++)
      {
         if(B.c[j] == 0.0) continue;

         int sign = g_mult_sign[i][j];
         int idx  = g_mult_idx[i][j];
         result.c[idx] += sign * A.c[i] * B.c[j];
      }
   }

   return result;
}

//+------------------------------------------------------------------+
//| Add two octonions: result = A + B                                |
//+------------------------------------------------------------------+
Octonion OctonionAdd(const Octonion &A, const Octonion &B)
{
   Octonion result;
   for(int i = 0; i < 8; i++)
      result.c[i] = A.c[i] + B.c[i];
   return result;
}

//+------------------------------------------------------------------+
//| Subtract two octonions: result = A - B                           |
//+------------------------------------------------------------------+
Octonion OctonionSub(const Octonion &A, const Octonion &B)
{
   Octonion result;
   for(int i = 0; i < 8; i++)
      result.c[i] = A.c[i] - B.c[i];
   return result;
}

//+------------------------------------------------------------------+
//| Scale an octonion: result = scalar * A                           |
//+------------------------------------------------------------------+
Octonion OctonionScale(const Octonion &A, double scalar)
{
   Octonion result;
   for(int i = 0; i < 8; i++)
      result.c[i] = A.c[i] * scalar;
   return result;
}

//+------------------------------------------------------------------+
//| Compute the norm (squared magnitude) of an octonion              |
//+------------------------------------------------------------------+
double OctonionNormSq(const Octonion &A)
{
   double sum = 0.0;
   for(int i = 0; i < 8; i++)
      sum += A.c[i] * A.c[i];
   return sum;
}

//+------------------------------------------------------------------+
//| Jordan Product: J(A,B) = (A*B + B*A) / 2  (symmetric)           |
//+------------------------------------------------------------------+
Octonion JordanProduct(const Octonion &A, const Octonion &B)
{
   Octonion AB = OctonionMultiply(A, B);
   Octonion BA = OctonionMultiply(B, A);
   Octonion sum = OctonionAdd(AB, BA);
   return OctonionScale(sum, 0.5);
}

//+------------------------------------------------------------------+
//| Commutator: C(A,B) = (A*B - B*A) / 2  (antisymmetric / shadow)  |
//+------------------------------------------------------------------+
Octonion Commutator(const Octonion &A, const Octonion &B)
{
   Octonion AB = OctonionMultiply(A, B);
   Octonion BA = OctonionMultiply(B, A);
   Octonion diff = OctonionSub(AB, BA);
   return OctonionScale(diff, 0.5);
}

//+------------------------------------------------------------------+
//| Compute z-score of value given array of historical values        |
//+------------------------------------------------------------------+
double ZScore(double value, const double &history[], int count)
{
   if(count < 2) return 0.0;

   double sum = 0.0;
   for(int i = 0; i < count; i++)
      sum += history[i];
   double mean = sum / count;

   double sq_sum = 0.0;
   for(int i = 0; i < count; i++)
      sq_sum += (history[i] - mean) * (history[i] - mean);
   double stdev = MathSqrt(sq_sum / count);

   if(stdev < 1e-12) return 0.0;
   return (value - mean) / stdev;
}

//+------------------------------------------------------------------+
//| Clamp value to [-1, 1] range                                     |
//+------------------------------------------------------------------+
double Clamp(double val, double lo, double hi)
{
   if(val < lo) return lo;
   if(val > hi) return hi;
   return val;
}

//+------------------------------------------------------------------+
//| Get log return for a given timeframe at bar index                |
//| return = log(close[shift] / close[shift+1])                      |
//+------------------------------------------------------------------+
double GetLogReturn(string symbol, ENUM_TIMEFRAMES tf, int shift)
{
   double c0 = iClose(symbol, tf, shift);
   double c1 = iClose(symbol, tf, shift + 1);
   if(c1 <= 0.0 || c0 <= 0.0) return 0.0;
   return MathLog(c0 / c1);
}

//+------------------------------------------------------------------+
//| Get volatility ratio: current range / average range              |
//| range = high - low for the bar                                   |
//+------------------------------------------------------------------+
double GetVolatilityRatio(string symbol, ENUM_TIMEFRAMES tf, int shift, int lookback)
{
   double currentRange = iHigh(symbol, tf, shift) - iLow(symbol, tf, shift);

   double sumRange = 0.0;
   int count = 0;
   for(int i = shift + 1; i <= shift + lookback && i < iBars(symbol, tf); i++)
   {
      sumRange += iHigh(symbol, tf, i) - iLow(symbol, tf, i);
      count++;
   }

   if(count == 0 || sumRange < 1e-12) return 1.0;
   double avgRange = sumRange / count;

   return currentRange / avgRange;
}

//+------------------------------------------------------------------+
//| Build an octonion from market features at given bar shift        |
//| c[0-3]: z-scored log returns (M5, M15, H1, H4)                  |
//| c[4-7]: z-scored volatility ratios (M5, M15, H1, H4)            |
//+------------------------------------------------------------------+
Octonion BuildMarketOctonion(string symbol, int shift, int lookback)
{
   Octonion oct;
   oct.Zero();

   ENUM_TIMEFRAMES tfs[4] = {PERIOD_M5, PERIOD_M15, PERIOD_H1, PERIOD_H4};

   //--- Compute log returns and their z-scores
   for(int t = 0; t < 4; t++)
   {
      //--- Gather history for z-score
      double retHistory[];
      ArrayResize(retHistory, lookback);
      for(int i = 0; i < lookback; i++)
         retHistory[i] = GetLogReturn(symbol, tfs[t], shift + i);

      double currentRet = retHistory[0];
      double z = ZScore(currentRet, retHistory, lookback);
      oct.c[t] = Clamp(z / 3.0, -1.0, 1.0);  // divide by 3 to get most values in [-1,1]
   }

   //--- Compute volatility ratios and their z-scores
   for(int t = 0; t < 4; t++)
   {
      double volHistory[];
      ArrayResize(volHistory, lookback);
      for(int i = 0; i < lookback; i++)
         volHistory[i] = GetVolatilityRatio(symbol, tfs[t], shift + i, 20);

      double currentVol = volHistory[0];
      double z = ZScore(currentVol, volHistory, lookback);
      oct.c[4 + t] = Clamp(z / 3.0, -1.0, 1.0);
   }

   return oct;
}

//+------------------------------------------------------------------+
//| Push shadow ratio into rolling history buffer                    |
//+------------------------------------------------------------------+
void PushShadowRatio(double ratio)
{
   g_shadowHistory[g_shadowWritePos] = ratio;
   g_shadowWritePos = (g_shadowWritePos + 1) % SHADOW_HISTORY_SIZE;
   if(g_shadowCount < SHADOW_HISTORY_SIZE)
      g_shadowCount++;
}

//+------------------------------------------------------------------+
//| Get shadow ratio from N bars ago (0 = most recent)               |
//+------------------------------------------------------------------+
double GetShadowHistory(int barsAgo)
{
   if(barsAgo >= g_shadowCount) return 0.0;
   // Most recent is at (g_shadowWritePos - 1), going backwards
   int idx = (g_shadowWritePos - 1 - barsAgo + SHADOW_HISTORY_SIZE * 2) % SHADOW_HISTORY_SIZE;
   return g_shadowHistory[idx];
}

//+------------------------------------------------------------------+
//| Check if we have an open position with our magic number          |
//+------------------------------------------------------------------+
bool HasOpenPosition(long &ticket, ENUM_POSITION_TYPE &posType)
{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong posTicket = PositionGetTicket(i);
      if(posTicket == 0) continue;
      if(PositionGetInteger(POSITION_MAGIC) == InpMagicNumber &&
         PositionGetString(POSITION_SYMBOL) == _Symbol)
      {
         ticket = (long)posTicket;
         posType = (ENUM_POSITION_TYPE)PositionGetInteger(POSITION_TYPE);
         return true;
      }
   }
   ticket = 0;
   return false;
}

//+------------------------------------------------------------------+
//| Calculate lot size for $1.00 max loss at given SL distance       |
//+------------------------------------------------------------------+
double CalculateLotSize(int slPoints)
{
   //--- Get tick value (value of 1 point move for 1.0 lot)
   double tickValue = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
   double tickSize  = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   double point     = SymbolInfoDouble(_Symbol, SYMBOL_POINT);

   if(tickValue <= 0.0 || tickSize <= 0.0 || point <= 0.0)
   {
      Print("ShadowGate: Cannot get tick info. tickValue=", tickValue,
            " tickSize=", tickSize, " point=", point);
      return 0.0;
   }

   //--- Value per point for 1.0 lot
   double valuePerPoint = tickValue * (point / tickSize);

   //--- Total dollar risk at 1.0 lot = valuePerPoint * slPoints
   double riskAt1Lot = valuePerPoint * slPoints;

   if(riskAt1Lot <= 0.0) return 0.0;

   //--- Lot size to risk exactly InpMaxLossDollars
   double lots = InpMaxLossDollars / riskAt1Lot;

   //--- Normalize to broker step
   double lotMin  = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double lotMax  = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double lotStep = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);

   if(lotStep <= 0.0) lotStep = 0.01;

   //--- Round down to nearest lot step
   lots = MathFloor(lots / lotStep) * lotStep;

   //--- Clamp
   if(lots < lotMin) return 0.0; // Can't meet risk requirement
   if(lots > lotMax) lots = lotMax;

   return lots;
}

//+------------------------------------------------------------------+
//| Find the dominant imaginary component direction                  |
//| Returns: sign of the largest absolute imaginary component        |
//| (positive = bullish intent, negative = bearish intent)           |
//+------------------------------------------------------------------+
int DominantDirection(const Octonion &jordan)
{
   double maxAbs = 0.0;
   double maxVal = 0.0;

   //--- Only look at imaginary components c[1] through c[7]
   for(int i = 1; i < 8; i++)
   {
      double absVal = MathAbs(jordan.c[i]);
      if(absVal > maxAbs)
      {
         maxAbs = absVal;
         maxVal = jordan.c[i];
      }
   }

   if(maxVal > 0.0) return +1;
   if(maxVal < 0.0) return -1;
   return 0;
}

//+------------------------------------------------------------------+
//| Expert initialization function                                    |
//+------------------------------------------------------------------+
int OnInit()
{
   //--- Build the octonion multiplication table from Fano plane
   BuildMultiplicationTable();

   //--- Initialize shadow history
   ArrayInitialize(g_shadowHistory, 0.0);
   g_shadowCount = 0;
   g_shadowWritePos = 0;

   //--- Setup trade object
   g_trade.SetExpertMagicNumber(InpMagicNumber);
   g_trade.SetDeviationInPoints(50); // slippage tolerance for BTCUSD
   g_trade.SetTypeFilling(ORDER_FILLING_IOC);

   g_lastBarTime = 0;
   g_lastExitReason = "None";

   Print("ShadowGate initialized. Magic=", InpMagicNumber,
         " Confidence threshold=", InpConfidenceThresh,
         " SL points=", InpSLPoints,
         " Max loss=$", InpMaxLossDollars);

   //--- Verify multiplication table integrity: e1*e2 should = e3
   Octonion test1, test2;
   test1.Zero(); test2.Zero();
   test1.c[1] = 1.0; // e1
   test2.c[2] = 1.0; // e2
   Octonion testResult = OctonionMultiply(test1, test2);
   if(MathAbs(testResult.c[3] - 1.0) > 1e-10)
   {
      Print("WARNING: Octonion multiplication table verification FAILED!");
      Print("e1*e2 expected e3(1.0), got c[3]=", testResult.c[3]);
      return INIT_FAILED;
   }
   Print("Octonion multiplication table verified: e1*e2=e3 OK");

   return INIT_SUCCEEDED;
}

//+------------------------------------------------------------------+
//| Expert deinitialization function                                  |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   Comment("");
   Print("ShadowGate deinitialized. Reason=", reason);
}

//+------------------------------------------------------------------+
//| Expert tick function                                              |
//+------------------------------------------------------------------+
void OnTick()
{
   //--- Only process on new bar
   datetime currentBarTime = iTime(_Symbol, PERIOD_M5, 0);
   if(currentBarTime == g_lastBarTime)
      return;
   g_lastBarTime = currentBarTime;

   //--- Ensure enough bars are available
   int barsAvailable = iBars(_Symbol, PERIOD_M5);
   if(barsAvailable < InpLookback + 10)
   {
      Comment("ShadowGate: Waiting for bars... (", barsAvailable, "/", InpLookback + 10, ")");
      return;
   }

   //--- Also check higher timeframes have enough data
   if(iBars(_Symbol, PERIOD_M15) < InpLookback + 10 ||
      iBars(_Symbol, PERIOD_H1)  < InpLookback + 10 ||
      iBars(_Symbol, PERIOD_H4)  < InpLookback + 10)
   {
      Comment("ShadowGate: Waiting for higher TF data...");
      return;
   }

   //--- Build octonions for current and previous bar
   Octonion A = BuildMarketOctonion(_Symbol, 1, InpLookback);  // bar 1 (just closed)
   Octonion B = BuildMarketOctonion(_Symbol, 2, InpLookback);  // bar 2 (previous)

   //--- Compute Jordan product (symmetric = trend integrity)
   Octonion jordan = JordanProduct(A, B);
   double jordanNorm = OctonionNormSq(jordan);

   //--- Compute Commutator (antisymmetric = shadow/chaos)
   Octonion comm = Commutator(A, B);
   double commNorm = OctonionNormSq(comm);

   //--- Confidence: proportion of symmetric (ordered) structure
   double totalNorm = jordanNorm + commNorm;
   double confidence = 0.0;
   if(totalNorm > 1e-15)
      confidence = jordanNorm / totalNorm;

   //--- Shadow Ratio = sqrt(commNorm) / sqrt(jordanNorm)
   double shadowRatio = 0.0;
   if(jordanNorm > 1e-15)
      shadowRatio = MathSqrt(commNorm) / MathSqrt(jordanNorm);
   else if(commNorm > 1e-15)
      shadowRatio = 99.0; // Pure chaos, no trend structure

   //--- Push shadow ratio to history
   PushShadowRatio(shadowRatio);

   //--- Dominant direction from Jordan product
   int direction = DominantDirection(jordan);

   //--- Check if we have an open position
   long posTicket = 0;
   ENUM_POSITION_TYPE posType;
   bool hasPosition = HasOpenPosition(posTicket, posType);

   string posStatus = "FLAT";

   //=========================================================
   // EXIT LOGIC - Shadow Decomposition (the innovation)
   //=========================================================
   if(hasPosition)
   {
      posStatus = (posType == POSITION_TYPE_BUY) ? "LONG" : "SHORT";
      bool shouldExit = false;
      string exitReason = "";

      //--- Fast exit: shadow ratio crosses above threshold from below
      //    Checks if current > InpShadowExitFast AND was below 0.8 within last 5 bars
      if(shadowRatio > InpShadowExitFast && g_shadowCount >= 2)
      {
         bool wasBelow = false;
         int checkBars = MathMin(5, g_shadowCount - 1);
         for(int i = 1; i <= checkBars; i++)
         {
            if(GetShadowHistory(i) < InpShadowExitSlow)
            {
               wasBelow = true;
               break;
            }
         }
         if(wasBelow)
         {
            shouldExit = true;
            exitReason = StringFormat("FAST EXIT: Shadow %.3f crossed %.1f (was <%.1f recently)",
                                      shadowRatio, InpShadowExitFast, InpShadowExitSlow);
         }
      }

      //--- Slow decay exit: shadow above threshold for N+ consecutive bars
      if(!shouldExit && g_shadowCount >= InpSlowDecayBars)
      {
         bool allAbove = true;
         for(int i = 0; i < InpSlowDecayBars; i++)
         {
            if(GetShadowHistory(i) < InpShadowExitSlow)
            {
               allAbove = false;
               break;
            }
         }
         if(allAbove)
         {
            shouldExit = true;
            exitReason = StringFormat("SLOW DECAY: Shadow >%.1f for %d bars",
                                      InpShadowExitSlow, InpSlowDecayBars);
         }
      }

      //--- Execute exit
      if(shouldExit)
      {
         Print("ShadowGate EXIT | Ticket=", posTicket, " | ", exitReason);
         g_lastExitReason = exitReason;

         if(!g_trade.PositionClose((ulong)posTicket))
         {
            Print("ShadowGate: Failed to close position. Error=", GetLastError());
         }
         else
         {
            Print("ShadowGate: Position closed successfully.");
            hasPosition = false;
            posStatus = "FLAT (just exited)";
         }
      }
   }

   //=========================================================
   // ENTRY LOGIC - Confidence-based with directional intent
   //=========================================================
   if(!hasPosition)
   {
      //--- Only enter if confidence exceeds threshold
      if(confidence > InpConfidenceThresh && direction != 0)
      {
         //--- Calculate lot size for $1.00 max loss
         double lots = CalculateLotSize(InpSLPoints);

         if(lots <= 0.0)
         {
            Print("ShadowGate: Lot size too small for risk parameters. Skipping entry.");
         }
         else
         {
            double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
            double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
            double point = SymbolInfoDouble(_Symbol, SYMBOL_POINT);

            double slDist = InpSLPoints * point;
            double tpDist = slDist * InpRiskReward;

            if(direction > 0) // LONG
            {
               double entryPrice = ask;
               double sl = NormalizeDouble(entryPrice - slDist, (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS));
               double tp = NormalizeDouble(entryPrice + tpDist, (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS));

               Print("ShadowGate LONG | Conf=", DoubleToString(confidence, 4),
                     " | Shadow=", DoubleToString(shadowRatio, 4),
                     " | Lots=", DoubleToString(lots, 4),
                     " | Entry=", entryPrice, " SL=", sl, " TP=", tp);

               if(!g_trade.Buy(lots, _Symbol, entryPrice, sl, tp, "ShadowGate"))
               {
                  Print("ShadowGate: Buy failed. Error=", GetLastError(),
                        " RetCode=", g_trade.ResultRetcode(),
                        " Comment=", g_trade.ResultComment());
               }
               else
               {
                  posStatus = "LONG (just entered)";
                  g_lastExitReason = "None";
               }
            }
            else if(direction < 0) // SHORT
            {
               double entryPrice = bid;
               double sl = NormalizeDouble(entryPrice + slDist, (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS));
               double tp = NormalizeDouble(entryPrice - tpDist, (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS));

               Print("ShadowGate SHORT | Conf=", DoubleToString(confidence, 4),
                     " | Shadow=", DoubleToString(shadowRatio, 4),
                     " | Lots=", DoubleToString(lots, 4),
                     " | Entry=", entryPrice, " SL=", sl, " TP=", tp);

               if(!g_trade.Sell(lots, _Symbol, entryPrice, sl, tp, "ShadowGate"))
               {
                  Print("ShadowGate: Sell failed. Error=", GetLastError(),
                        " RetCode=", g_trade.ResultRetcode(),
                        " Comment=", g_trade.ResultComment());
               }
               else
               {
                  posStatus = "SHORT (just entered)";
                  g_lastExitReason = "None";
               }
            }
         }
      }
   }

   //=========================================================
   // CHART DISPLAY
   //=========================================================
   string display = "";
   display += "--- ShadowGate v1.0 ---\n";
   display += StringFormat("Shadow Ratio:     %.4f", shadowRatio);
   if(shadowRatio < 0.5)       display += "  [INTACT]\n";
   else if(shadowRatio < 0.8)  display += "  [STABLE]\n";
   else if(shadowRatio < 1.0)  display += "  [WEAKENING]\n";
   else                        display += "  [COLLAPSED]\n";
   display += StringFormat("Confidence:       %.4f", confidence);
   if(confidence > InpConfidenceThresh) display += "  [TRADEABLE]\n";
   else                                 display += "  [LOW]\n";
   display += StringFormat("Jordan Norm:      %.6f\n", jordanNorm);
   display += StringFormat("Commutator Norm:  %.6f\n", commNorm);
   display += StringFormat("Direction:        %s\n", direction > 0 ? "BULLISH" : (direction < 0 ? "BEARISH" : "NEUTRAL"));
   display += StringFormat("Position:         %s\n", posStatus);
   display += StringFormat("Last Exit:        %s\n", g_lastExitReason);
   display += StringFormat("Bar Time:         %s\n", TimeToString(currentBarTime, TIME_DATE|TIME_MINUTES));

   //--- Shadow history sparkline
   display += "Shadow History:   ";
   int histCount = MathMin(g_shadowCount, SHADOW_HISTORY_SIZE);
   for(int i = histCount - 1; i >= 0; i--)
   {
      double val = GetShadowHistory(i);
      if(val < 0.5)      display += ".";
      else if(val < 0.8) display += "o";
      else if(val < 1.0) display += "O";
      else               display += "X";
   }
   display += "\n";

   Comment(display);
}

//+------------------------------------------------------------------+
