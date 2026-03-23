import { useState, useEffect, useCallback } from "react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  LineChart,
  Line,
  Legend,
  Cell,
} from "recharts";
import {
  AlertTriangle,
  Shield,
  Activity,
  Users,
  RefreshCw,
  ChevronDown,
  ChevronUp,
  Network,
  Brain,
  Zap,
} from "lucide-react";
import { fetchStatus, fetchDetection, DetectionResult, StatusResult } from "@/lib/api";

const FRAUD_COLOR = "#ef4444";
const SAFE_COLOR = "#22c55e";
const PRIMARY_COLOR = "#3b82f6";
const WARNING_COLOR = "#f59e0b";

function StatCard({
  icon: Icon,
  label,
  value,
  sub,
  color = "blue",
}: {
  icon: React.ElementType;
  label: string;
  value: string | number;
  sub?: string;
  color?: "blue" | "red" | "green" | "yellow";
}) {
  const colorMap = {
    blue: "text-blue-600 bg-blue-50",
    red: "text-red-600 bg-red-50",
    green: "text-green-600 bg-green-50",
    yellow: "text-yellow-600 bg-yellow-50",
  };
  return (
    <div className="bg-card border border-card-border rounded-xl p-5 shadow-sm">
      <div className="flex items-center gap-3 mb-3">
        <div className={`p-2 rounded-lg ${colorMap[color]}`}>
          <Icon size={18} />
        </div>
        <span className="text-sm text-muted-foreground font-medium">{label}</span>
      </div>
      <div className="text-2xl font-bold text-foreground">{value}</div>
      {sub && <div className="text-xs text-muted-foreground mt-1">{sub}</div>}
    </div>
  );
}

function RiskBar({ score }: { score: number }) {
  const pct = Math.round(score * 100);
  const color = score > 0.7 ? FRAUD_COLOR : score > 0.5 ? WARNING_COLOR : SAFE_COLOR;
  return (
    <div className="flex items-center gap-2">
      <div className="flex-1 h-2 bg-muted rounded-full overflow-hidden">
        <div
          className="h-full rounded-full transition-all"
          style={{ width: `${pct}%`, backgroundColor: color }}
        />
      </div>
      <span className="text-xs font-mono w-9 text-right" style={{ color }}>
        {pct}%
      </span>
    </div>
  );
}

function ConfusionMatrix({ matrix }: { matrix: number[][] }) {
  if (!matrix || matrix.length < 2) return null;
  const labels = ["Normal", "Fraud"];
  return (
    <div className="overflow-x-auto">
      <table className="text-sm border-collapse">
        <thead>
          <tr>
            <th className="p-2 text-muted-foreground text-left" colSpan={2} rowSpan={2}></th>
            <th className="p-2 text-center text-muted-foreground font-medium" colSpan={2}>
              Predicted
            </th>
          </tr>
          <tr>
            {labels.map((l) => (
              <th key={l} className="p-2 text-center text-xs font-semibold text-foreground">
                {l}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={i}>
              {i === 0 && (
                <th
                  className="p-2 text-muted-foreground font-medium text-xs"
                  rowSpan={2}
                  style={{ writingMode: "vertical-lr", transform: "rotate(180deg)" }}
                >
                  Actual
                </th>
              )}
              <th className="p-2 text-xs font-semibold text-foreground">{labels[i]}</th>
              {row.map((val, j) => {
                const isDiag = i === j;
                return (
                  <td
                    key={j}
                    className={`p-3 text-center font-bold text-sm rounded ${
                      isDiag ? "bg-primary/10 text-primary" : "bg-destructive/10 text-destructive"
                    }`}
                  >
                    {val}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function Dashboard() {
  const [status, setStatus] = useState<StatusResult | null>(null);
  const [data, setData] = useState<DetectionResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [threshold, setThreshold] = useState(0.3);
  const [showAllRisks, setShowAllRisks] = useState(false);
  const [polling, setPolling] = useState(true);

  const pollStatus = useCallback(async () => {
    try {
      const s = await fetchStatus();
      setStatus(s);
      if (s.ready) {
        setPolling(false);
        await loadDetection();
      }
    } catch (e: any) {
      setStatus({ status: "error", message: "Cannot connect to ML backend. Make sure it is running.", ready: false });
      setPolling(false);
    }
  }, []);

  const loadDetection = useCallback(async (thresh?: number) => {
    setLoading(true);
    setError(null);
    try {
      const result = await fetchDetection(thresh ?? threshold);
      setData(result);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, [threshold]);

  useEffect(() => {
    pollStatus();
  }, []);

  useEffect(() => {
    if (!polling) return;
    const interval = setInterval(pollStatus, 3000);
    return () => clearInterval(interval);
  }, [polling, pollStatus]);

  const handleThresholdChange = async (val: number) => {
    setThreshold(val);
    if (data) {
      await loadDetection(val);
    }
  };

  const topRisks = data?.risk_scores?.slice(0, showAllRisks ? 50 : 10) ?? [];
  const barChartData = data?.risk_scores?.slice(0, 20).map((r) => ({
    account: r.account.replace("BankA_", "").replace("BankB_", "B_").replace("BankC_", "C_"),
    score: Math.round(r.risk_score * 100),
    suspicious: r.is_suspicious,
  })) ?? [];

  const trainingData = data?.training_log ?? [];

  if (!status?.ready && polling) {
    return (
      <div className="min-h-screen bg-background flex items-center justify-center">
        <div className="text-center max-w-md px-4">
          <div className="w-16 h-16 mx-auto mb-4 rounded-full bg-primary/10 flex items-center justify-center">
            <Brain className="text-primary animate-pulse" size={32} />
          </div>
          <h1 className="text-xl font-bold text-foreground mb-2">Training GNN Model</h1>
          <p className="text-muted-foreground text-sm mb-4">
            {status?.message ?? "Connecting to ML backend..."}
          </p>
          <div className="flex items-center justify-center gap-2 text-xs text-muted-foreground">
            <div className="w-2 h-2 rounded-full bg-primary animate-bounce" style={{ animationDelay: "0ms" }} />
            <div className="w-2 h-2 rounded-full bg-primary animate-bounce" style={{ animationDelay: "150ms" }} />
            <div className="w-2 h-2 rounded-full bg-primary animate-bounce" style={{ animationDelay: "300ms" }} />
          </div>
          <p className="text-xs text-muted-foreground mt-4">
            Building graph, running federated learning, training 2-layer GCN...
          </p>
        </div>
      </div>
    );
  }

  if (status?.status === "error" || (!polling && !data && !loading)) {
    return (
      <div className="min-h-screen bg-background flex items-center justify-center">
        <div className="text-center max-w-md px-4">
          <div className="w-16 h-16 mx-auto mb-4 rounded-full bg-destructive/10 flex items-center justify-center">
            <AlertTriangle className="text-destructive" size={32} />
          </div>
          <h1 className="text-xl font-bold text-foreground mb-2">Backend Not Ready</h1>
          <p className="text-muted-foreground text-sm mb-4">
            {status?.message ?? error ?? "Cannot connect to ML backend."}
          </p>
          <button
            onClick={() => { setPolling(true); pollStatus(); }}
            className="px-4 py-2 bg-primary text-primary-foreground rounded-lg text-sm font-medium hover:opacity-90"
          >
            Retry Connection
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-background">
      <header className="bg-sidebar text-sidebar-foreground border-b border-sidebar-border sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-primary flex items-center justify-center">
              <Shield size={18} className="text-white" />
            </div>
            <div>
              <h1 className="text-base font-bold text-sidebar-foreground">AML Detection</h1>
              <p className="text-xs text-sidebar-foreground/60">Graph Neural Network · Federated Learning</p>
            </div>
          </div>
          <div className="flex items-center gap-3">
            {data && (
              <span className="text-xs bg-green-500/20 text-green-400 px-2 py-1 rounded-full">
                Model Ready
              </span>
            )}
            <button
              onClick={() => loadDetection()}
              disabled={loading}
              className="flex items-center gap-1.5 px-3 py-1.5 bg-primary text-white rounded-lg text-xs font-medium hover:opacity-90 disabled:opacity-50"
            >
              <RefreshCw size={13} className={loading ? "animate-spin" : ""} />
              {loading ? "Running..." : "Re-detect"}
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 py-6 space-y-6">
        {error && (
          <div className="bg-destructive/10 border border-destructive/20 text-destructive rounded-lg px-4 py-3 text-sm">
            {error}
          </div>
        )}

        {data && (
          <>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              <StatCard
                icon={AlertTriangle}
                label="Suspicious Accounts"
                value={data.total_suspicious}
                sub={`of ${data.total_accounts} accounts`}
                color="red"
              />
              <StatCard
                icon={Activity}
                label="Model Accuracy"
                value={`${(data.accuracy * 100).toFixed(1)}%`}
                sub={data.model_info.split("(")[0].trim()}
                color="green"
              />
              <StatCard
                icon={Users}
                label="Total Accounts"
                value={data.total_accounts}
                sub={`${data.total_transactions} transactions`}
                color="blue"
              />
              <StatCard
                icon={Zap}
                label="Detection Threshold"
                value={`${(threshold * 100).toFixed(0)}%`}
                sub="Fraud probability cutoff"
                color="yellow"
              />
            </div>

            <div className="bg-card border border-card-border rounded-xl p-5 shadow-sm">
              <div className="flex items-center justify-between mb-4">
                <h2 className="font-semibold text-foreground">Detection Threshold</h2>
                <span className="text-sm font-mono text-primary">{(threshold * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={threshold}
                onChange={(e) => handleThresholdChange(parseFloat(e.target.value))}
                className="w-full accent-primary"
              />
              <div className="flex justify-between text-xs text-muted-foreground mt-1">
                <span>0% (more alerts)</span>
                <span>100% (fewer alerts)</span>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div className="bg-card border border-card-border rounded-xl p-5 shadow-sm">
                <h2 className="font-semibold text-foreground mb-4">Risk Scores — Top 20 Accounts</h2>
                {barChartData.length > 0 ? (
                  <ResponsiveContainer width="100%" height={280}>
                    <BarChart data={barChartData} margin={{ left: -10, bottom: 40 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                      <XAxis
                        dataKey="account"
                        tick={{ fontSize: 9, fill: "hsl(var(--muted-foreground))" }}
                        angle={-45}
                        textAnchor="end"
                        interval={0}
                      />
                      <YAxis
                        tick={{ fontSize: 10, fill: "hsl(var(--muted-foreground))" }}
                        domain={[0, 100]}
                        tickFormatter={(v) => `${v}%`}
                      />
                      <Tooltip
                        formatter={(v) => [`${v}%`, "Risk Score"]}
                        contentStyle={{
                          background: "hsl(var(--card))",
                          border: "1px solid hsl(var(--border))",
                          borderRadius: "8px",
                          fontSize: "12px",
                        }}
                      />
                      <Bar dataKey="score" radius={[4, 4, 0, 0]}>
                        {barChartData.map((entry, i) => (
                          <Cell
                            key={i}
                            fill={entry.suspicious ? FRAUD_COLOR : PRIMARY_COLOR}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                ) : (
                  <p className="text-muted-foreground text-sm">No risk score data</p>
                )}
                <div className="flex items-center gap-4 mt-2 text-xs text-muted-foreground">
                  <span className="flex items-center gap-1"><span className="w-3 h-3 rounded-sm" style={{ background: FRAUD_COLOR }} />Suspicious</span>
                  <span className="flex items-center gap-1"><span className="w-3 h-3 rounded-sm" style={{ background: PRIMARY_COLOR }} />Normal</span>
                </div>
              </div>

              <div className="bg-card border border-card-border rounded-xl p-5 shadow-sm">
                <h2 className="font-semibold text-foreground mb-4">Training Progress (GCN)</h2>
                {trainingData.length > 0 ? (
                  <ResponsiveContainer width="100%" height={280}>
                    <LineChart data={trainingData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                      <XAxis
                        dataKey="epoch"
                        tick={{ fontSize: 10, fill: "hsl(var(--muted-foreground))" }}
                        label={{ value: "Epoch", position: "insideBottom", offset: -2, fontSize: 10 }}
                      />
                      <YAxis
                        tick={{ fontSize: 10, fill: "hsl(var(--muted-foreground))" }}
                        domain={[0, 1]}
                      />
                      <Tooltip
                        contentStyle={{
                          background: "hsl(var(--card))",
                          border: "1px solid hsl(var(--border))",
                          borderRadius: "8px",
                          fontSize: "12px",
                        }}
                      />
                      <Legend />
                      <Line type="monotone" dataKey="loss" stroke={FRAUD_COLOR} strokeWidth={2} dot={false} name="Loss" />
                      <Line type="monotone" dataKey="accuracy" stroke={SAFE_COLOR} strokeWidth={2} dot={false} name="Accuracy" />
                    </LineChart>
                  </ResponsiveContainer>
                ) : (
                  <p className="text-muted-foreground text-sm">No training data</p>
                )}
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              <div className="bg-card border border-card-border rounded-xl p-5 shadow-sm lg:col-span-2">
                <div className="flex items-center justify-between mb-4">
                  <h2 className="font-semibold text-foreground">Risk Score Table</h2>
                  <span className="text-xs text-muted-foreground">{topRisks.length} of {data.risk_scores.length} accounts</span>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="border-b border-border">
                        <th className="text-left text-muted-foreground font-medium pb-2 pr-4">#</th>
                        <th className="text-left text-muted-foreground font-medium pb-2 pr-4">Account</th>
                        <th className="text-left text-muted-foreground font-medium pb-2 pr-4 w-40">Risk Score</th>
                        <th className="text-left text-muted-foreground font-medium pb-2">Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {topRisks.map((r, i) => (
                        <tr key={r.account} className="border-b border-border/50 hover:bg-muted/30">
                          <td className="py-2 pr-4 text-muted-foreground">{i + 1}</td>
                          <td className="py-2 pr-4 font-mono text-xs">{r.account}</td>
                          <td className="py-2 pr-4 w-40">
                            <RiskBar score={r.risk_score} />
                          </td>
                          <td className="py-2">
                            <span
                              className={`text-xs px-2 py-0.5 rounded-full font-medium ${
                                r.is_suspicious
                                  ? "bg-red-100 text-red-700 dark:bg-red-900/30 dark:text-red-400"
                                  : "bg-green-100 text-green-700 dark:bg-green-900/30 dark:text-green-400"
                              }`}
                            >
                              {r.is_suspicious ? "Suspicious" : "Normal"}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <button
                  onClick={() => setShowAllRisks(!showAllRisks)}
                  className="mt-3 flex items-center gap-1 text-xs text-primary hover:underline"
                >
                  {showAllRisks ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                  {showAllRisks ? "Show less" : `Show all ${data.risk_scores.length} accounts`}
                </button>
              </div>

              <div className="space-y-4">
                <div className="bg-card border border-card-border rounded-xl p-5 shadow-sm">
                  <div className="flex items-center gap-2 mb-3">
                    <Network size={16} className="text-primary" />
                    <h2 className="font-semibold text-foreground">Important Nodes</h2>
                  </div>
                  <p className="text-xs text-muted-foreground mb-3">Top influential accounts by GNN score + degree centrality</p>
                  <div className="space-y-2">
                    {data.important_nodes.map((n, i) => (
                      <div key={n.account} className="flex items-start gap-2 p-2 rounded-lg bg-muted/40">
                        <span className="text-xs font-bold text-muted-foreground w-4 shrink-0 mt-0.5">{i + 1}</span>
                        <div className="flex-1 min-w-0">
                          <p className="text-xs font-mono text-foreground truncate">{n.account}</p>
                          <div className="flex gap-2 mt-0.5">
                            <span className="text-xs text-muted-foreground">deg: {n.degree}</span>
                            <span className="text-xs text-muted-foreground">risk: {(n.risk_score * 100).toFixed(0)}%</span>
                          </div>
                        </div>
                        <span className="text-xs font-semibold text-primary shrink-0">
                          {(n.combined_score * 100).toFixed(0)}%
                        </span>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="bg-card border border-card-border rounded-xl p-5 shadow-sm">
                  <h2 className="font-semibold text-foreground mb-3">Confusion Matrix</h2>
                  <ConfusionMatrix matrix={data.confusion_matrix} />
                </div>
              </div>
            </div>

            {data.suspicious_accounts.length > 0 && (
              <div className="bg-card border border-card-border rounded-xl p-5 shadow-sm">
                <div className="flex items-center gap-2 mb-3">
                  <AlertTriangle size={16} className="text-destructive" />
                  <h2 className="font-semibold text-foreground">
                    Suspicious Accounts ({data.total_suspicious})
                  </h2>
                </div>
                <div className="flex flex-wrap gap-2">
                  {data.suspicious_accounts.map((acc) => (
                    <span key={acc} className="text-xs font-mono bg-red-50 dark:bg-red-900/20 text-red-700 dark:text-red-400 border border-red-200 dark:border-red-800 px-2 py-1 rounded-lg">
                      {acc}
                    </span>
                  ))}
                </div>
              </div>
            )}

            <div className="bg-card border border-card-border rounded-xl p-5 shadow-sm">
              <h2 className="font-semibold text-foreground mb-3">Model Information</h2>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm">
                <div className="space-y-2">
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Architecture:</span>
                    <span className="font-medium">2-Layer GCN (PyTorch Geometric)</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Federated Clients:</span>
                    <span className="font-medium">3 (simulated)</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Aggregation:</span>
                    <span className="font-medium">Federated Averaging</span>
                  </div>
                </div>
                <div className="space-y-2">
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Node Features:</span>
                    <span className="font-medium">Degree, Amount, Frequency (9)</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Graph Type:</span>
                    <span className="font-medium">Directed (NetworkX)</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Device:</span>
                    <span className="font-medium">CPU</span>
                  </div>
                </div>
              </div>
              <p className="text-xs text-muted-foreground mt-3 pt-3 border-t border-border">
                Note: EvolveGCN can be used as an extension for temporal graph learning, where node embeddings evolve over time with GRU/LSTM-based weight updates, enabling dynamic fraud detection on streaming transactions.
              </p>
            </div>
          </>
        )}

        {loading && !data && (
          <div className="flex items-center justify-center py-20">
            <div className="text-center">
              <RefreshCw size={32} className="animate-spin text-primary mx-auto mb-3" />
              <p className="text-muted-foreground text-sm">Loading detection results...</p>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
