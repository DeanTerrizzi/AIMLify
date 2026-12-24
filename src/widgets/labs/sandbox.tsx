import { useCallback, useEffect, useState } from 'react';
import { Play, Square } from 'lucide-react';
import { CodeEditor } from '@/components/CodeEditor';
import { OutputConsole, PythonStatusPill } from '@/components/CodeExercise';
import { Button, Segmented } from '@/components/ui';
import { python, type RunResult } from '@/lib/python';
import { str, type WidgetProps } from '../common';

const EXAMPLES: Record<string, { label: string; code: string }> = {
  numpy: {
    label: 'NumPy warm-up',
    code: `import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(5, 3))          # 5 examples, 3 features
w = np.array([0.5, -1.0, 2.0])       # one weight per feature
b = 0.1

# One matrix-vector product scores every example at once (no Python loop).
scores = X @ w + b
print("scores:", np.round(scores, 3))

# Broadcasting: standardise each column with its own mean and std.
Z = (X - X.mean(axis=0)) / X.std(axis=0)
print("column means after standardising:", np.round(Z.mean(axis=0), 6))
print("shapes:", X.shape, w.shape, scores.shape)
`,
  },
  sklearn: {
    label: 'scikit-learn',
    code: `from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1,797 handwritten digits, 8 x 8 pixels each (shipped with scikit-learn).
X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

models = {
    "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "random forest": RandomForestClassifier(n_estimators=200, random_state=0),
}
for name, model in models.items():
    model.fit(X_train, y_train)
    print(f"{name:>20}: test accuracy = {model.score(X_test, y_test):.3f}")
`,
  },
  gd: {
    label: 'Gradient descent',
    code: `import numpy as np

rng = np.random.default_rng(1)
X = np.c_[np.ones(200), rng.uniform(0, 4, 200)]   # bias column + one feature
y = 0.8 + 0.9 * X[:, 1] + rng.normal(0, 0.5, 200)

w = np.zeros(2)
lr = 0.05
for step in range(2001):
    grad = 2 / len(y) * X.T @ (X @ w - y)         # gradient of the mean squared error
    w -= lr * grad
    if step % 500 == 0:
        print(f"step {step:>4}: w = {np.round(w, 4)}, mse = {np.mean((X @ w - y) ** 2):.4f}")

w_exact = np.linalg.lstsq(X, y, rcond=None)[0]
print("closed form:", np.round(w_exact, 4))
`,
  },
  plot: {
    label: 'Plot a boundary',
    code: `import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.svm import SVC

X, y = make_moons(n_samples=200, noise=0.2, random_state=0)
clf = SVC(kernel="rbf", gamma=2, C=1).fit(X, y)

xx, yy = np.meshgrid(np.linspace(-1.5, 2.5, 200), np.linspace(-1, 1.5, 200))
zz = clf.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.contourf(xx, yy, zz > 0, alpha=0.25, cmap="coolwarm")
ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="k", s=25)
ax.set(title=f"RBF SVM: training accuracy {clf.score(X, y):.2f}")
plt.show()
`,
  },
  pandas: {
    label: 'pandas',
    code: `import numpy as np
import pandas as pd

rng = np.random.default_rng(3)
df = pd.DataFrame({
    "plan": rng.choice(["free", "pro", "team"], 1000, p=[0.6, 0.3, 0.1]),
    "sessions": rng.poisson(8, 1000),
    "churned": rng.random(1000) < 0.15,
})
df.loc[df.plan == "free", "churned"] |= rng.random((df.plan == "free").sum()) < 0.1

summary = df.groupby("plan").agg(users=("plan", "size"), avg_sessions=("sessions", "mean"), churn_rate=("churned", "mean"))
print(summary.round(3))
print("\\nMissing values:", int(df.isna().sum().sum()))
`,
  },
};

/**
 * Props: `code` (a lesson's own starting program, shown first as `label`, default "This lesson") and
 * `example` (which built-in example to open when there's no `code`).
 */
export function PythonSandbox(props: WidgetProps) {
  const lessonCode = typeof props.code === 'string' ? props.code : undefined;
  const examples = lessonCode ? { lesson: { label: str(props, 'label', 'This lesson'), code: lessonCode }, ...EXAMPLES } : EXAMPLES;
  const first = lessonCode ? 'lesson' : str(props, 'example', 'numpy');
  const [example, setExample] = useState(first in examples ? first : 'numpy');
  const [code, setCode] = useState(examples[first in examples ? first : 'numpy'].code);
  const [output, setOutput] = useState('');
  const [result, setResult] = useState<RunResult | null>(null);
  const [running, setRunning] = useState(false);

  useEffect(() => {
    void python.prepare();
  }, []);

  const run = useCallback(async () => {
    if (running) return;
    setRunning(true);
    setOutput('');
    setResult(null);
    const res = await python.run(code, { onOutput: (t) => setOutput((o) => o + t), timeoutMs: 120000 });
    setResult(res);
    setRunning(false);
  }, [code, running]);

  return (
    <div className="space-y-3" onFocusCapture={() => python.warmUp()}>
      <div className="flex flex-wrap items-center gap-3">
        <Segmented
          size="sm"
          value={example}
          onChange={(k) => {
            setExample(k);
            setCode(examples[k].code);
          }}
          options={Object.entries(examples).map(([k, v]) => ({ value: k, label: v.label }))}
        />
        <div className="ml-auto">
          <PythonStatusPill />
        </div>
      </div>
      <CodeEditor value={code} onChange={setCode} onRun={() => void run()} minHeight={props.compact ? '200px' : '320px'} maxHeight="560px" />
      <div className="flex items-center gap-2">
        <Button variant="primary" onClick={() => void run()} disabled={running}>
          <Play className="h-4 w-4" /> Run
        </Button>
        {running && (
          <Button variant="ghost" onClick={() => python.stop()}>
            <Square className="h-4 w-4" /> Stop
          </Button>
        )}
        <span className="text-xs text-faint">
          <span className="keyboard-hint">⌘/Ctrl + Enter runs. </span>NumPy is built in. pandas, scikit-learn and matplotlib (plots appear below) download the first time you use them; scikit-learn is about 19 MB.
        </span>
      </div>
      <OutputConsole output={output} result={result} running={running} />
    </div>
  );
}
