//+------------------------------------------------------------------+
//|                                          JellyfishOrganism.mq5   |
//|        Jellyfish Bio-Architecture Quantum Trading Engine v1.0     |
//|                                QuantumChildren / DooDoo 2026      |
//|                                                                   |
//| 9 biological systems mapped via pseudo-logarithm operators:       |
//|   1. NerveNet       — Graph Laplacian diffusion (backbone)        |
//|   2. Gastrovascular — Convolution digestion + distribution        |
//|   3. BellMusculature— Oscillation contraction/expansion           |
//|   4. Cnidocytes     — Sigmoid threshold (stinging cells)          |
//|   5. Rhopalia       — DFT regime detection (sensory)              |
//|   6. Mesoglea       — Exponential damping (structural jelly)      |
//|   7. Turritopsis    — Givens rotation (immortality cycle)         |
//|   8. Mitochondria   — ATP energy gating (stamina)                 |
//|   9. StrengthFluid  — Viscosity control (signal speed)            |
//|                                                                   |
//| 32 TE transponders wired as nerve net edges:                      |
//|   Background (9)   = self-loop coherence                          |
//|   Highlighted (17) = forward signal pathways                      |
//|   Evolutionary (6) = feedback loops                               |
//|                                                                   |
//| ATR_MULT is HARDCODED. Not an input.                              |
//| $1.00 max SL per trade. Sacred. Non-negotiable.                   |
//+------------------------------------------------------------------+
#property copyright "QuantumChildren / DooDoo 2026"
#property link      ""
#property version   "1.00"
#property strict
#property description "Jellyfish Bio-Architecture Quantum Trading Engine"

#include <Trade\Trade.mqh>

//+------------------------------------------------------------------+
//| HARDCODED CONSTANTS -- NOT INPUTS                                 |
//+------------------------------------------------------------------+
#define ATR_MULT           0.0438
#define MAX_SL_DOLLARS     1.00
#define TP_MULTIPLIER      3.0
#define ROLLING_SL_MULT    1.5
#define PARTIAL_TP_PCT     50.0
#define ATR_PERIOD_VAL     14
#define N_SYSTEMS          9
#define N_TE_BACKGROUND    9
#define N_TE_HIGHLIGHTED   17
#define N_TE_EVOLUTIONARY  6
#define N_TE_TOTAL         32
#define N_TE_STACK         6
#define STATE_DIM          24
#define BELL_FREQ          0.5
#define BELL_AMP           0.3
#define CNIDO_SHARPNESS    5.0
#define CNIDO_THRESHOLD    0.0
#define MESOGLEA_DAMPING   0.1
#define DIFFUSION_RATE     0.1
#define RHOPALIA_COMPONENTS 4

//+------------------------------------------------------------------+
//| INPUT PARAMETERS                                                  |
//+------------------------------------------------------------------+
input group "=== INSTANCE ==="
input int      MagicNumber         = 400001;
input string   InstanceName        = "JFO_001";

input group "=== SIGNAL ==="
input double   ConfidenceThreshold = 0.30;

input group "=== GRID ==="
input int      MaxPositions        = 5;
input int      CheckInterval       = 30;
input bool     TradeEnabled        = true;

input group "=== RISK ==="
input double   DailyDDLimit        = 4.5;
input double   MaxDDLimit          = 9.0;

//+------------------------------------------------------------------+
//| DATA STRUCTURES                                                   |
//+------------------------------------------------------------------+

// TE transponder
struct TETransponder
{
   string bio_name;
   double weight;
};

// TE stack layer
struct TEStackLayer
{
   string name;
   double scale;
   double insertion_rate;
};

// Nerve net (9x9 adjacency matrix)
struct NerveNetState
{
   double adjacency[N_SYSTEMS][N_SYSTEMS];
   double laplacian[N_SYSTEMS][N_SYSTEMS];
   double per_system[N_SYSTEMS];
   double diffused[N_SYSTEMS];
};

// Bell musculature
struct BellState
{
   double phase;
   double cycle_state;
};

// Mesoglea
struct MesogleaState
{
   double stress_level;
};

// Turritopsis
struct TurritopsisState
{
   int    stagnation_count;
   int    generation;
   double rotation_angle;
   double last_fitness;
};

// Mitochondria
struct MitoState
{
   double atp_pool;
   double energy_scale;
};

// Strength fluid
struct FluidState
{
   double viscosity;
};

// Full organism state
struct OrganismState
{
   double        state_vec[STATE_DIM];
   NerveNetState nerve_net;
   BellState     bell;
   MesogleaState mesoglea;
   TurritopsisState turritopsis;
   MitoState     mito;
   FluidState    fluid;
   double        regime_entropy;
   bool          risk_fired;
   double        signal_direction;
   double        signal_strength;
   double        signal_chaos;
   bool          risk_gate;
};

// Trade signal
struct TradeSignal
{
   double direction;    // +1 buy, -1 sell, 0 flat
   double strength;     // signal confidence [0,1]
   double chaos;        // chaos level
   bool   risk_gate;    // true = safe to trade
   string regime;       // market regime label
};

//+------------------------------------------------------------------+
//| GLOBALS                                                           |
//+------------------------------------------------------------------+
CTrade         g_trade;
int            g_atr_handle;
double         g_account_start;
datetime       g_last_check;
int            g_tick_count;

// Organism state
OrganismState  g_organism;

// TE transponders (all 32)
TETransponder  g_te_bg[N_TE_BACKGROUND];
TETransponder  g_te_hl[N_TE_HIGHLIGHTED];
TETransponder  g_te_ev[N_TE_EVOLUTIONARY];

// TE reinforcement stack (6 layers)
TEStackLayer   g_te_stack[N_TE_STACK];

// Forward edges for highlighted TEs (src, dst pairs)
int g_fwd_src[N_TE_HIGHLIGHTED] = {0,0,0,0,0,0,0,0, 1,1,1, 2,2, 3,3, 4,4};
int g_fwd_dst[N_TE_HIGHLIGHTED] = {1,2,3,4,5,6,7,8, 2,3,4, 3,4, 4,5, 5,6};

// Feedback edges for evolutionary TEs
int g_fbk_src[N_TE_EVOLUTIONARY] = {6,5,7,8,6,5};
int g_fbk_dst[N_TE_EVOLUTIONARY] = {0,0,0,0,1,2};

// System names
string g_sys_names[N_SYSTEMS] = {
   "NerveNet","Gastro","Bell","Cnido","Rhopalia","Mesoglea","Turritopsis","Mito","Fluid"
};

//+------------------------------------------------------------------+
//| Initialize TE transponders                                        |
//+------------------------------------------------------------------+
void InitTETransponders()
{
   // Background (9) — self-loop coherence
   g_te_bg[0].bio_name="Penelope";         g_te_bg[0].weight=18.42;
   g_te_bg[1].bio_name="Transib";          g_te_bg[1].weight=19.93;
   g_te_bg[2].bio_name="CR1_Jockey";       g_te_bg[2].weight=26.75;
   g_te_bg[3].bio_name="LTR_Palindrome";   g_te_bg[3].weight=31.75;
   g_te_bg[4].bio_name="Polinton";         g_te_bg[4].weight=20.78;
   g_te_bg[5].bio_name="Maverick";         g_te_bg[5].weight=20.07;
   g_te_bg[6].bio_name="SINE";             g_te_bg[6].weight=28.75;
   g_te_bg[7].bio_name="Alu_Expansion";    g_te_bg[7].weight=28.30;
   g_te_bg[8].bio_name="ERV_Reactivation"; g_te_bg[8].weight=30.75;

   // Highlighted (17) — forward pathways
   g_te_hl[0].bio_name="BEL_Pao";        g_te_hl[0].weight=19.31;
   g_te_hl[1].bio_name="DIRS1";           g_te_hl[1].weight=20.52;
   g_te_hl[2].bio_name="Ty3_Gypsy";       g_te_hl[2].weight=30.16;
   g_te_hl[3].bio_name="LINE";            g_te_hl[3].weight=31.48;
   g_te_hl[4].bio_name="RTE";             g_te_hl[4].weight=26.58;
   g_te_hl[5].bio_name="VIPER_Ngaro";     g_te_hl[5].weight=19.61;
   g_te_hl[6].bio_name="CACTA";           g_te_hl[6].weight=22.84;
   g_te_hl[7].bio_name="Crypton";         g_te_hl[7].weight=18.19;
   g_te_hl[8].bio_name="Helitron";        g_te_hl[8].weight=24.84;
   g_te_hl[9].bio_name="hobo";            g_te_hl[9].weight=20.52;
   g_te_hl[10].bio_name="I_Element";      g_te_hl[10].weight=23.39;
   g_te_hl[11].bio_name="Mutator";        g_te_hl[11].weight=23.52;
   g_te_hl[12].bio_name="RAG_Like";       g_te_hl[12].weight=13.77;
   g_te_hl[13].bio_name="SVA_Regulatory"; g_te_hl[13].weight=22.36;
   g_te_hl[14].bio_name="HERV_Synapse";   g_te_hl[14].weight=29.72;
   g_te_hl[15].bio_name="L1_Somatic";     g_te_hl[15].weight=31.48;
   g_te_hl[16].bio_name="L1_Neuronal";    g_te_hl[16].weight=31.48;

   // Evolutionary (6) — feedback loops
   g_te_ev[0].bio_name="Crossover";    g_te_ev[0].weight=15.61;
   g_te_ev[1].bio_name="LSTM_Pattern"; g_te_ev[1].weight=15.97;
   g_te_ev[2].bio_name="Extinction";   g_te_ev[2].weight=15.61;
   g_te_ev[3].bio_name="RL_Memory";    g_te_ev[3].weight=19.93;
   g_te_ev[4].bio_name="Confidence";   g_te_ev[4].weight=16.19;
   g_te_ev[5].bio_name="DMT_Bridge";   g_te_ev[5].weight=12.97;

   // TE reinforcement stack (6 layers)
   g_te_stack[0].name="SINE";           g_te_stack[0].scale=0.01; g_te_stack[0].insertion_rate=0.5;
   g_te_stack[1].name="LINE";           g_te_stack[1].scale=0.05; g_te_stack[1].insertion_rate=0.4;
   g_te_stack[2].name="DNA_transposon"; g_te_stack[2].scale=0.10; g_te_stack[2].insertion_rate=0.3;
   g_te_stack[3].name="LTR_retro";      g_te_stack[3].scale=0.25; g_te_stack[3].insertion_rate=0.25;
   g_te_stack[4].name="ERV";            g_te_stack[4].scale=0.50; g_te_stack[4].insertion_rate=0.2;
   g_te_stack[5].name="Giant_TE";       g_te_stack[5].scale=1.00; g_te_stack[5].insertion_rate=0.15;
}

//+------------------------------------------------------------------+
//| Build adjacency matrix + Laplacian                                |
//+------------------------------------------------------------------+
void BuildNerveNet()
{
   double max_w = 0;

   // Clear
   ArrayInitialize(g_organism.nerve_net.adjacency, 0.0);

   // Self-loops from background
   for(int i = 0; i < N_TE_BACKGROUND; i++)
   {
      g_organism.nerve_net.adjacency[i][i] = g_te_bg[i].weight;
      if(g_te_bg[i].weight > max_w) max_w = g_te_bg[i].weight;
   }

   // Forward edges from highlighted
   for(int i = 0; i < N_TE_HIGHLIGHTED; i++)
   {
      g_organism.nerve_net.adjacency[g_fwd_src[i]][g_fwd_dst[i]] = g_te_hl[i].weight;
      if(g_te_hl[i].weight > max_w) max_w = g_te_hl[i].weight;
   }

   // Feedback edges from evolutionary
   for(int i = 0; i < N_TE_EVOLUTIONARY; i++)
   {
      g_organism.nerve_net.adjacency[g_fbk_src[i]][g_fbk_dst[i]] = g_te_ev[i].weight;
      if(g_te_ev[i].weight > max_w) max_w = g_te_ev[i].weight;
   }

   // Normalize and build Laplacian: L = D - A_norm
   if(max_w < 1e-10) max_w = 1.0;
   for(int i = 0; i < N_SYSTEMS; i++)
   {
      double row_sum = 0;
      for(int j = 0; j < N_SYSTEMS; j++)
      {
         g_organism.nerve_net.adjacency[i][j] /= max_w;
         row_sum += g_organism.nerve_net.adjacency[i][j];
      }
      for(int j = 0; j < N_SYSTEMS; j++)
      {
         g_organism.nerve_net.laplacian[i][j] = -g_organism.nerve_net.adjacency[i][j];
      }
      g_organism.nerve_net.laplacian[i][i] += row_sum;
   }
}

//+------------------------------------------------------------------+
//| Psi_1: Nerve Net — Graph Laplacian diffusion                      |
//+------------------------------------------------------------------+
void NerveNetPropagate(double viscosity)
{
   double effective_rate = DIFFUSION_RATE / viscosity;
   for(int i = 0; i < N_SYSTEMS; i++)
   {
      double lap_sum = 0;
      for(int j = 0; j < N_SYSTEMS; j++)
         lap_sum += g_organism.nerve_net.laplacian[i][j] * g_organism.nerve_net.per_system[j];
      g_organism.nerve_net.diffused[i] = g_organism.nerve_net.per_system[i] - effective_rate * lap_sum;
   }
}

//+------------------------------------------------------------------+
//| Psi_2: Gastrovascular — Gaussian convolution                      |
//+------------------------------------------------------------------+
void GastrovascularDigest(double &state[], int n)
{
   // 5-point Gaussian kernel
   double kernel[5] = {0.0614, 0.2448, 0.3877, 0.2448, 0.0614};
   double temp[];
   ArrayResize(temp, n);
   ArrayInitialize(temp, 0.0);

   double e_in = 0, e_out = 0;
   for(int i = 0; i < n; i++) e_in += MathAbs(state[i]);

   for(int i = 0; i < n; i++)
   {
      double sum = 0;
      for(int k = -2; k <= 2; k++)
      {
         int idx = i + k;
         if(idx < 0) idx = 0;
         if(idx >= n) idx = n - 1;
         sum += state[idx] * kernel[k + 2];
      }
      temp[i] = sum;
      e_out += MathAbs(sum);
   }

   // Energy conservation
   double ratio = (e_out > 1e-12) ? e_in / e_out : 1.0;
   for(int i = 0; i < n; i++)
      state[i] = temp[i] * ratio;
}

//+------------------------------------------------------------------+
//| Psi_3: Bell Musculature — Oscillation                             |
//+------------------------------------------------------------------+
void BellContract(double &state[], int n)
{
   double omega = 2.0 * M_PI * BELL_FREQ;
   double modulation = 1.0 + BELL_AMP * MathSin(omega * g_organism.bell.phase);
   for(int i = 0; i < n; i++)
      state[i] *= modulation;
   g_organism.bell.phase += 1.0;
   g_organism.bell.cycle_state = MathSin(omega * g_organism.bell.phase);
}

//+------------------------------------------------------------------+
//| Psi_4: Cnidocytes — Sigmoid threshold                             |
//+------------------------------------------------------------------+
double Sigmoid(double x, double alpha, double theta)
{
   return 1.0 / (1.0 + MathExp(-alpha * (x - theta)));
}

void CnidocyteSting(double &state[], int n)
{
   for(int i = 0; i < n; i++)
   {
      double gate = Sigmoid(state[i], CNIDO_SHARPNESS, CNIDO_THRESHOLD);
      state[i] *= gate;
   }
}

bool CnidocyteFireCheck(double risk_value)
{
   double activation = Sigmoid(risk_value, CNIDO_SHARPNESS, CNIDO_THRESHOLD);
   return (activation > 0.8);
}

//+------------------------------------------------------------------+
//| Psi_5: Rhopalia — Manual DFT regime sensing                       |
//+------------------------------------------------------------------+
double RhopaliaRegimeEntropy(double &state[], int n)
{
   // Compute power spectrum via DFT (small n, no FFT needed)
   int n_freq = n / 2 + 1;
   double power[];
   ArrayResize(power, n_freq);
   double total_power = 0;

   for(int k = 0; k < n_freq; k++)
   {
      double re = 0, im = 0;
      for(int t = 0; t < n; t++)
      {
         double angle = 2.0 * M_PI * k * t / n;
         re += state[t] * MathCos(angle);
         im -= state[t] * MathSin(angle);
      }
      power[k] = re * re + im * im;
      total_power += power[k];
   }

   // Shannon entropy of power distribution
   if(total_power < 1e-12) return 0;
   double entropy = 0;
   for(int k = 0; k < n_freq; k++)
   {
      double p = power[k] / total_power;
      if(p > 1e-12)
         entropy -= p * MathLog(p) / MathLog(2.0);
   }
   return entropy;
}

void RhopaliaSense(double &state[], int n)
{
   // Keep top RHOPALIA_COMPONENTS frequencies, zero others
   int n_freq = n / 2 + 1;
   double mag[];
   double re_arr[], im_arr[];
   ArrayResize(mag, n_freq);
   ArrayResize(re_arr, n_freq);
   ArrayResize(im_arr, n_freq);

   // Forward DFT
   for(int k = 0; k < n_freq; k++)
   {
      re_arr[k] = 0; im_arr[k] = 0;
      for(int t = 0; t < n; t++)
      {
         double angle = 2.0 * M_PI * k * t / n;
         re_arr[k] += state[t] * MathCos(angle);
         im_arr[k] -= state[t] * MathSin(angle);
      }
      mag[k] = MathSqrt(re_arr[k] * re_arr[k] + im_arr[k] * im_arr[k]);
   }

   // Find threshold for top components
   double sorted_mag[];
   ArrayCopy(sorted_mag, mag);
   ArraySort(sorted_mag);
   int cutoff_idx = MathMax(0, n_freq - RHOPALIA_COMPONENTS);
   double threshold_val = (cutoff_idx < n_freq) ? sorted_mag[cutoff_idx] : 0;

   // Zero out below threshold
   for(int k = 0; k < n_freq; k++)
   {
      if(mag[k] < threshold_val)
      {
         re_arr[k] = 0;
         im_arr[k] = 0;
      }
   }

   // Inverse DFT
   for(int t = 0; t < n; t++)
   {
      double val = 0;
      for(int k = 0; k < n_freq; k++)
      {
         double angle = 2.0 * M_PI * k * t / n;
         val += re_arr[k] * MathCos(angle) - im_arr[k] * MathSin(angle);
      }
      state[t] = val / n;
   }
}

//+------------------------------------------------------------------+
//| Psi_6: Mesoglea — Exponential damping                             |
//+------------------------------------------------------------------+
void MesogleaAbsorb(double &state[], int n, double drawdown)
{
   g_organism.mesoglea.stress_level = MathMin(
      g_organism.mesoglea.stress_level + drawdown * 0.1, 10.0);
   double effective = MESOGLEA_DAMPING * (1.0 + g_organism.mesoglea.stress_level);
   for(int i = 0; i < n; i++)
      state[i] *= MathExp(-effective * MathAbs(state[i]));
}

void MesogleaRecover()
{
   g_organism.mesoglea.stress_level = MathMax(0, g_organism.mesoglea.stress_level - 0.05);
}

//+------------------------------------------------------------------+
//| Psi_7: Turritopsis — Givens rotation (regeneration)               |
//+------------------------------------------------------------------+
bool TurritopsisCheckRegen(double current_fitness)
{
   bool improved = false;
   if(g_organism.turritopsis.last_fitness > 0)
      improved = (current_fitness < g_organism.turritopsis.last_fitness);
   g_organism.turritopsis.last_fitness = current_fitness;

   if(improved)
      g_organism.turritopsis.stagnation_count = 0;
   else
      g_organism.turritopsis.stagnation_count++;

   return (g_organism.turritopsis.stagnation_count >= 5);
}

void TurritopsisRegenerate(double &state[], int n)
{
   g_organism.turritopsis.generation++;
   g_organism.turritopsis.rotation_angle +=
      M_PI / (4.0 * g_organism.turritopsis.generation);

   double cos_a = MathCos(g_organism.turritopsis.rotation_angle);
   double sin_a = MathSin(g_organism.turritopsis.rotation_angle);

   for(int k = 0; k < n - 1; k += 2)
   {
      double a = state[k];
      double b = state[k + 1];
      state[k]     = cos_a * a - sin_a * b;
      state[k + 1] = sin_a * a + cos_a * b;
   }
   g_organism.turritopsis.stagnation_count = 0;
}

//+------------------------------------------------------------------+
//| Psi_8: Mitochondria — ATP energy gating                           |
//+------------------------------------------------------------------+
void MitoProduce(double fitness_delta)
{
   if(fitness_delta < 0)
   {
      double production = MathMin(MathAbs(fitness_delta) * 2.0,
                                  5.0 - g_organism.mito.atp_pool);
      g_organism.mito.atp_pool += production;
   }
   else
   {
      g_organism.mito.atp_pool *= 0.95;
      g_organism.mito.atp_pool = MathMax(g_organism.mito.atp_pool, 0.1);
   }
   g_organism.mito.energy_scale = g_organism.mito.atp_pool / 1.0;
}

//+------------------------------------------------------------------+
//| Psi_9: Strength Fluid — Viscosity control                         |
//+------------------------------------------------------------------+
void FluidAdjust(double volatility, double trend_strength)
{
   double target = g_organism.fluid.viscosity + volatility * 2.0 - MathAbs(trend_strength) * 1.5;
   g_organism.fluid.viscosity += 0.1 * (target - g_organism.fluid.viscosity);
   g_organism.fluid.viscosity = MathMax(0.3, MathMin(5.0, g_organism.fluid.viscosity));
}

//+------------------------------------------------------------------+
//| TE Reinforcement — bidirectional stack application                 |
//+------------------------------------------------------------------+
void TEStackApply(double &state[], int n)
{
   double forward[], inverted[];
   ArrayResize(forward, n);
   ArrayResize(inverted, n);
   ArrayCopy(forward, state);
   ArrayCopy(inverted, state);

   // Forward: SINE -> Giant
   for(int layer = 0; layer < N_TE_STACK; layer++)
   {
      for(int i = 0; i < n; i++)
      {
         double r = (double)MathRand() / 32767.0;
         if(r < g_te_stack[layer].insertion_rate)
         {
            double jump = MathRand() / 32767.0 * 2.0 - 1.0;  // [-1, 1]
            forward[i] += jump * g_te_stack[layer].scale;
         }
      }
   }

   // Inverted: Giant -> SINE
   for(int layer = N_TE_STACK - 1; layer >= 0; layer--)
   {
      for(int i = 0; i < n; i++)
      {
         double r = (double)MathRand() / 32767.0;
         if(r < g_te_stack[layer].insertion_rate)
         {
            double jump = MathRand() / 32767.0 * 2.0 - 1.0;
            inverted[i] += jump * g_te_stack[layer].scale;
         }
      }
   }

   // Average
   for(int i = 0; i < n; i++)
      state[i] = (forward[i] + inverted[i]) / 2.0;
}

//+------------------------------------------------------------------+
//| Collect market data into 24D state vector                         |
//+------------------------------------------------------------------+
void CollectMarketState(double &state[], double &drawdown, double &volatility, double &trend)
{
   ArrayResize(state, STATE_DIM);
   ArrayInitialize(state, 0.0);

   MqlRates rates[];
   ArraySetAsSeries(rates, true);
   int copied = CopyRates(_Symbol, PERIOD_CURRENT, 0, 30, rates);
   if(copied < 24) return;

   double atr_buf[];
   ArraySetAsSeries(atr_buf, true);
   CopyBuffer(g_atr_handle, 0, 0, 14, atr_buf);
   double atr_val = (ArraySize(atr_buf) > 0) ? atr_buf[0] : 0;

   // Fill 24D state from price data
   for(int i = 0; i < 6; i++)
   {
      state[i]      = (rates[i].close - rates[i].open) / (atr_val + 1e-10);  // normalized returns
      state[i + 6]  = (rates[i].high - rates[i].low) / (atr_val + 1e-10);    // range
      state[i + 12] = (double)rates[i].tick_volume / 1000.0;                  // volume
      state[i + 18] = rates[i].close / (rates[0].close + 1e-10) - 1.0;       // relative price
   }

   // Volatility from ATR
   double avg_close = 0;
   for(int i = 0; i < 14; i++) avg_close += rates[i].close;
   avg_close /= 14.0;
   volatility = atr_val / (avg_close + 1e-10);

   // Trend from linear regression slope of last 14 closes
   double sum_x = 0, sum_y = 0, sum_xy = 0, sum_xx = 0;
   for(int i = 0; i < 14; i++)
   {
      sum_x += i;
      sum_y += rates[i].close;
      sum_xy += i * rates[i].close;
      sum_xx += i * i;
   }
   double slope = (14 * sum_xy - sum_x * sum_y) / (14 * sum_xx - sum_x * sum_x + 1e-10);
   trend = slope / (atr_val + 1e-10);
   trend = MathMax(-1.0, MathMin(1.0, trend));

   // Drawdown
   double equity = AccountInfoDouble(ACCOUNT_EQUITY);
   double balance = AccountInfoDouble(ACCOUNT_BALANCE);
   drawdown = (balance > 0) ? MathMax(0, (balance - equity) / balance) : 0;
}

//+------------------------------------------------------------------+
//| Full organism processing pipeline                                  |
//+------------------------------------------------------------------+
TradeSignal ProcessOrganism()
{
   TradeSignal sig;
   sig.direction = 0;
   sig.strength  = 0;
   sig.chaos     = 0;
   sig.risk_gate = false;
   sig.regime    = "unknown";

   double state[];
   double drawdown, volatility, trend;
   CollectMarketState(state, drawdown, volatility, trend);
   if(ArraySize(state) < STATE_DIM) return sig;

   g_tick_count++;

   // === Psi_9: Fluid viscosity ===
   FluidAdjust(volatility, trend);

   // === Psi_1: Nerve Net ===
   int chunk = STATE_DIM / N_SYSTEMS;
   for(int i = 0; i < N_SYSTEMS; i++)
   {
      double sum = 0;
      int cnt = 0;
      for(int j = i * chunk; j < MathMin((i + 1) * chunk, STATE_DIM); j++)
      {
         sum += state[j];
         cnt++;
      }
      g_organism.nerve_net.per_system[i] = (cnt > 0) ? sum / cnt : 0;
   }

   NerveNetPropagate(g_organism.fluid.viscosity);

   for(int i = 0; i < N_SYSTEMS; i++)
   {
      for(int j = i * chunk; j < MathMin((i + 1) * chunk, STATE_DIM); j++)
         state[j] += g_organism.nerve_net.diffused[i] * 0.1;
   }

   // === Psi_2: Gastrovascular ===
   GastrovascularDigest(state, STATE_DIM);

   // === Psi_3: Bell ===
   BellContract(state, STATE_DIM);

   // === Psi_4: Cnidocytes ===
   CnidocyteSting(state, STATE_DIM);
   g_organism.risk_fired = CnidocyteFireCheck(drawdown);

   // === Psi_5: Rhopalia ===
   RhopaliaSense(state, STATE_DIM);
   g_organism.regime_entropy = RhopaliaRegimeEntropy(state, STATE_DIM);

   // === Psi_6: Mesoglea ===
   MesogleaAbsorb(state, STATE_DIM, drawdown);
   MesogleaRecover();

   // === Psi_7: Turritopsis ===
   double fitness = 0;
   for(int i = 0; i < STATE_DIM; i++) fitness += MathAbs(state[i]);
   if(TurritopsisCheckRegen(fitness))
      TurritopsisRegenerate(state, STATE_DIM);

   // === Psi_8: Mitochondria ===
   static double s_prev_fitness = 0;
   double delta = fitness - s_prev_fitness;
   s_prev_fitness = fitness;
   MitoProduce(delta);
   for(int i = 0; i < STATE_DIM; i++)
      state[i] *= g_organism.mito.energy_scale;

   // === TE reinforcement ===
   TEStackApply(state, STATE_DIM);

   // === Extract trading signal ===
   // Direction from first 3 dims (like control_vec in aoi_collapse)
   double dir_sum = state[0] + state[1] + state[2];
   sig.direction = (dir_sum > 0) ? 1.0 : (dir_sum < 0 ? -1.0 : 0.0);

   // Strength from mean absolute value
   double abs_sum = 0;
   for(int i = 0; i < STATE_DIM; i++) abs_sum += MathAbs(state[i]);
   sig.strength = abs_sum / STATE_DIM;

   // Chaos from variance
   double mean = 0;
   for(int i = 0; i < STATE_DIM; i++) mean += state[i];
   mean /= STATE_DIM;
   double var = 0;
   for(int i = 0; i < STATE_DIM; i++) var += (state[i] - mean) * (state[i] - mean);
   sig.chaos = MathSqrt(var / STATE_DIM);

   // Risk gate
   sig.risk_gate = !g_organism.risk_fired;

   // Regime label
   if(g_organism.regime_entropy < 2.0)
      sig.regime = "structured";
   else if(g_organism.regime_entropy < 4.0)
      sig.regime = "transitional";
   else
      sig.regime = "chaotic";

   // Copy state for logging
   ArrayCopy(g_organism.state_vec, state);

   return sig;
}

//+------------------------------------------------------------------+
//| Calculate lot size for $1.00 max SL                               |
//+------------------------------------------------------------------+
double CalcLotSize(double sl_points)
{
   if(sl_points <= 0) return 0;
   double tick_value = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
   double tick_size  = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   double min_lot    = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double max_lot    = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double lot_step   = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);

   if(tick_value <= 0 || tick_size <= 0) return min_lot;

   double dollar_per_point = tick_value / tick_size;
   double lots = MAX_SL_DOLLARS / (sl_points * dollar_per_point);

   // Round to lot step
   lots = MathFloor(lots / lot_step) * lot_step;
   lots = MathMax(min_lot, MathMin(max_lot, lots));
   return lots;
}

//+------------------------------------------------------------------+
//| Count open positions for this EA                                   |
//+------------------------------------------------------------------+
int CountPositions()
{
   int count = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      if(PositionSelectByTicket(PositionGetTicket(i)))
      {
         if(PositionGetInteger(POSITION_MAGIC) == MagicNumber &&
            PositionGetString(POSITION_SYMBOL) == _Symbol)
            count++;
      }
   }
   return count;
}

//+------------------------------------------------------------------+
//| Check drawdown limits                                              |
//+------------------------------------------------------------------+
bool CheckDrawdownLimits()
{
   double equity  = AccountInfoDouble(ACCOUNT_EQUITY);
   double balance = AccountInfoDouble(ACCOUNT_BALANCE);
   if(balance <= 0) return false;

   double dd_pct = (balance - equity) / balance * 100.0;

   if(dd_pct >= MaxDDLimit)
   {
      Print("[JFO] MAX DD LIMIT HIT: ", DoubleToString(dd_pct, 2), "%");
      return false;
   }
   if(dd_pct >= DailyDDLimit)
   {
      Print("[JFO] Daily DD limit hit: ", DoubleToString(dd_pct, 2), "%");
      return false;
   }
   return true;
}

//+------------------------------------------------------------------+
//| Execute trade                                                      |
//+------------------------------------------------------------------+
void ExecuteTrade(TradeSignal &sig)
{
   if(!TradeEnabled) return;
   if(!sig.risk_gate) return;
   if(sig.strength < ConfidenceThreshold) return;
   if(MathAbs(sig.direction) < 0.5) return;
   if(CountPositions() >= MaxPositions) return;
   if(!CheckDrawdownLimits()) return;

   double atr_buf[];
   ArraySetAsSeries(atr_buf, true);
   CopyBuffer(g_atr_handle, 0, 0, 1, atr_buf);
   if(ArraySize(atr_buf) < 1) return;

   double atr = atr_buf[0];
   double sl_dist = atr * ATR_MULT;
   double tp_dist = sl_dist * TP_MULTIPLIER;

   if(sl_dist <= 0) return;
   double lots = CalcLotSize(sl_dist);
   if(lots <= 0) return;

   double price, sl, tp;
   string comment = StringFormat("[JFO] %s str=%.2f chaos=%.2f %s gen=%d",
      InstanceName, sig.strength, sig.chaos, sig.regime,
      g_organism.turritopsis.generation);

   if(sig.direction > 0)
   {
      price = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
      sl = price - sl_dist;
      tp = price + tp_dist;
      g_trade.Buy(lots, _Symbol, price, sl, tp, comment);
   }
   else
   {
      price = SymbolInfoDouble(_Symbol, SYMBOL_BID);
      sl = price + sl_dist;
      tp = price - tp_dist;
      g_trade.Sell(lots, _Symbol, price, sl, tp, comment);
   }
}

//+------------------------------------------------------------------+
//| Manage rolling SL                                                  |
//+------------------------------------------------------------------+
void ManagePositions()
{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(!PositionSelectByTicket(ticket)) continue;
      if(PositionGetInteger(POSITION_MAGIC) != MagicNumber) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;

      double open_price = PositionGetDouble(POSITION_PRICE_OPEN);
      double current_sl = PositionGetDouble(POSITION_SL);
      double current_tp = PositionGetDouble(POSITION_TP);
      long   pos_type   = PositionGetInteger(POSITION_TYPE);

      double atr_buf[];
      ArraySetAsSeries(atr_buf, true);
      CopyBuffer(g_atr_handle, 0, 0, 1, atr_buf);
      if(ArraySize(atr_buf) < 1) continue;
      double atr = atr_buf[0];
      double sl_dist = atr * ATR_MULT;

      // Rolling SL: if price moved ROLLING_SL_MULT * sl_dist in profit, move SL to breakeven
      double current_price;
      if(pos_type == POSITION_TYPE_BUY)
      {
         current_price = SymbolInfoDouble(_Symbol, SYMBOL_BID);
         double trigger = open_price + sl_dist * ROLLING_SL_MULT;
         if(current_price >= trigger && current_sl < open_price)
         {
            double new_sl = open_price + SymbolInfoDouble(_Symbol, SYMBOL_POINT);
            g_trade.PositionModify(ticket, new_sl, current_tp);
         }
      }
      else
      {
         current_price = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
         double trigger = open_price - sl_dist * ROLLING_SL_MULT;
         if(current_price <= trigger && current_sl > open_price)
         {
            double new_sl = open_price - SymbolInfoDouble(_Symbol, SYMBOL_POINT);
            g_trade.PositionModify(ticket, new_sl, current_tp);
         }
      }
   }
}

//+------------------------------------------------------------------+
//| Expert initialization                                              |
//+------------------------------------------------------------------+
int OnInit()
{
   g_trade.SetExpertMagicNumber(MagicNumber);
   g_atr_handle = iATR(_Symbol, PERIOD_CURRENT, ATR_PERIOD_VAL);
   if(g_atr_handle == INVALID_HANDLE)
   {
      Print("[JFO] FATAL: Cannot create ATR indicator");
      return INIT_FAILED;
   }

   g_account_start = AccountInfoDouble(ACCOUNT_BALANCE);
   g_last_check = 0;
   g_tick_count = 0;

   // Initialize organism state
   g_organism.bell.phase = 0;
   g_organism.bell.cycle_state = 0;
   g_organism.mesoglea.stress_level = 0;
   g_organism.turritopsis.stagnation_count = 0;
   g_organism.turritopsis.generation = 0;
   g_organism.turritopsis.rotation_angle = 0;
   g_organism.turritopsis.last_fitness = 0;
   g_organism.mito.atp_pool = 1.0;
   g_organism.mito.energy_scale = 1.0;
   g_organism.fluid.viscosity = 1.0;
   g_organism.risk_fired = false;
   g_organism.regime_entropy = 0;

   // Initialize TEs and build nerve net
   InitTETransponders();
   BuildNerveNet();

   Print("[JFO] ", InstanceName, " initialized on ", _Symbol,
         " | Magic=", MagicNumber,
         " | 32 TEs wired | 9 bio-systems active");

   return INIT_SUCCEEDED;
}

//+------------------------------------------------------------------+
//| Expert deinitialization                                            |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   if(g_atr_handle != INVALID_HANDLE)
      IndicatorRelease(g_atr_handle);
   Print("[JFO] ", InstanceName, " shutdown. Gen=",
         g_organism.turritopsis.generation,
         " Ticks=", g_tick_count);
}

//+------------------------------------------------------------------+
//| Expert tick function                                               |
//+------------------------------------------------------------------+
void OnTick()
{
   // Check interval
   datetime now = TimeCurrent();
   if(now - g_last_check < CheckInterval) return;
   g_last_check = now;

   // Process organism
   TradeSignal sig = ProcessOrganism();

   // Execute if signal is strong enough
   ExecuteTrade(sig);

   // Manage existing positions
   ManagePositions();

   // Periodic logging
   if(g_tick_count % 10 == 0)
   {
      Print(StringFormat(
         "[JFO] tick=%d dir=%.0f str=%.3f chaos=%.3f regime=%s "
         "ATP=%.2f visc=%.2f stress=%.2f gen=%d bell=%s",
         g_tick_count, sig.direction, sig.strength, sig.chaos, sig.regime,
         g_organism.mito.atp_pool, g_organism.fluid.viscosity,
         g_organism.mesoglea.stress_level, g_organism.turritopsis.generation,
         (g_organism.bell.cycle_state > 0 ? "EXPAND" : "CONTRACT")
      ));
   }
}
//+------------------------------------------------------------------+
