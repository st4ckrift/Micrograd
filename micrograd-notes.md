# Building micrograd: Notes
**Video:** Andrej Karpathy, "The spelled-out intro to neural networks and backpropagation: building micrograd"
**Link:** https://youtu.be/VMj-3S1tku0
**Repo:** https://github.com/karpathy/micrograd
**Series:** Neural Networks: Zero to Hero (lecture 1)

---

## 1. What is micrograd?
- A tiny **autograd engine** (automatic gradient engine). The core is about 100 lines of Python.
- It implements **backpropagation**: computing the gradient of a loss with respect to every input and weight.
- It works on **scalars** (single numbers), not tensors. That's for teaching only; PyTorch does the same math on tensors to run fast.
- On top of it sits a small neural-net library (`Neuron`, `Layer`, `MLP`), about 50 lines.

> Key idea: backprop is just the **chain rule from calculus** applied recursively over a graph of operations. Everything else is efficiency.

---

## 2. Derivatives, intuitively
- The derivative is how much the output changes when you nudge the input a tiny bit:

  ```
  f'(x) ≈ (f(x + h) - f(x)) / h      # h very small, e.g. 0.0001
  ```
- Example: `f(x) = 3x² - 4x + 5`. Then `f'(x) = 6x - 4`, so the slope at x=3 is 14.
- With multiple inputs (`d = a*b + c`), nudge one input and keep the others fixed. That gives the **partial derivative**:
  - `∂d/∂a = b`, `∂d/∂b = a`, `∂d/∂c = 1`

---

## 3. The `Value` object
Wraps a scalar and remembers how it was made:

```python
class Value:
    def __init__(self, data, _children=(), _op='', label=''):
        self.data = data
        self.grad = 0.0              # dL/d(this value), starts at 0
        self._backward = lambda: None
        self._prev = set(_children)  # nodes that produced this one
        self._op = _op               # the op that produced it ('+', '*', ...)
        self.label = label
```

- Every operation (`+`, `*`, `tanh`, ...) returns a **new Value** whose children are its inputs.
- This builds a **computational graph** (a DAG) as you compute the forward pass.
- Karpathy draws the graph with **graphviz** (`draw_dot`) to make it visual.

---

## 4. Manual backprop (the important intuition)
Start at the output `L` and work backwards:
- `dL/dL = 1`
- **`+` node:** passes the gradient through unchanged to both inputs (it acts as a gradient "distributor").
  - If `c = a + b`, then `a.grad += c.grad` and `b.grad += c.grad`
- **`*` node:** each input gets the *other* input times the output's gradient.
  - If `c = a * b`, then `a.grad += b.data * c.grad` and `b.grad += a.data * c.grad`
- **Chain rule:** `dL/da = dL/dc · dc/da`, meaning local derivative × upstream gradient.

**One optimization step by hand:** nudge each leaf in the direction of its gradient (`a.data += 0.01 * a.grad`) and L goes up. Flip the sign to make a loss go down. That's gradient descent.

---

## 5. A neuron
```
out = tanh( Σ(wᵢ · xᵢ) + b )
```
- `x` = inputs, `w` = weights (the synapse strengths), `b` = bias (the neuron's "trigger happiness")
- `tanh` is the activation (squashes output into (-1, 1))
- Local derivative of tanh: `d/dx tanh(x) = 1 - tanh(x)²`

---

## 6. Automating backward
Each op defines its own `_backward` closure:

```python
def __mul__(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data * other.data, (self, other), '*')
    def _backward():
        self.grad  += other.data * out.grad
        other.grad += self.data  * out.grad
    out._backward = _backward
    return out

def tanh(self):
    t = math.tanh(self.data)
    out = Value(t, (self,), 'tanh')
    def _backward():
        self.grad += (1 - t**2) * out.grad
    out._backward = _backward
    return out
```

Then `backward()` on the final node:

```python
def backward(self):
    topo, visited = [], set()
    def build(v):
        if v not in visited:
            visited.add(v)
            for child in v._prev:
                build(child)
            topo.append(v)
    build(self)
    self.grad = 1.0
    for node in reversed(topo):
        node._backward()
```

- **Topological sort** makes sure a node's gradient is complete before it gets passed back to its children.

---

## 7. The `+=` bug ⚠️
- If a variable is used **more than once** (e.g. `b = a + a`), gradients from each use must **add up** (the multivariable chain rule).
- Using `=` instead of `+=` overwrites them, so the gradients come out wrong.
- That's why `grad` accumulates. It's also why you must **zero the grads** before each backward pass.

---

## 8. More operations
- Allow `Value + int`, `2 * Value` via `__radd__` and `__rmul__`
- `__pow__` (power rule: `n · x^(n-1)`), `exp` (derivative = itself), division as `a * b**-1`, subtraction as `a + (-b)`
- You can break `tanh` into smaller ops (exp, +, /). You get the same gradients. **How granular your ops are is up to you**, as long as you know each local derivative.

---

## 9. Same thing in PyTorch
```python
import torch
x1 = torch.tensor([2.0], dtype=torch.double, requires_grad=True)
# ... build the same neuron ...
o.backward()
print(x1.grad)
```
- Gives the same gradients as micrograd. PyTorch just does it on tensors, in parallel.

---

## 10. Building a neural net library
```python
class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-1,1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1,1))
    def __call__(self, x):
        act = sum((wi*xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh()
    def parameters(self):
        return self.w + [self.b]

class Layer:
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]
    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs
    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]

class MLP:
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i+1]) for i in range(len(nouts))]
    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
    def parameters(self):
        return [p for l in self.layers for p in l.parameters()]

n = MLP(3, [4, 4, 1])   # 3 inputs, two hidden layers of 4, 1 output
```

---

## 11. Training loop (gradient descent)
Tiny dataset: 4 examples, 3 inputs each, targets `ys = [1, -1, -1, 1]`.

```python
for k in range(20):
    # forward
    ypred = [n(x) for x in xs]
    loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))  # MSE loss

    # zero grad  (the classic forgotten step!)
    for p in n.parameters():
        p.grad = 0.0

    # backward
    loss.backward()

    # update
    for p in n.parameters():
        p.data += -0.05 * p.grad    # step AGAINST the gradient

    print(k, loss.data)
```

- **Loss** is one number measuring how wrong the network is. Lower is better.
- **Learning rate** (0.05): too small trains slowly, too big blows up.
- **Forgetting to zero the grads** is a real bug Karpathy runs into live. Gradients keep piling up across steps.

---

## 12. Big takeaways
1. A neural net is just a **mathematical expression**. Data and weights go in, a prediction comes out.
2. **Loss** measures how bad the predictions are.
3. **Backprop** = chain rule over the graph, giving `∂loss/∂weight` for every weight.
4. **Gradient descent** = nudge each weight a little against its gradient, then repeat.
5. GPT-scale models use **exactly the same loop**, just with billions of parameters, tensors and fancier losses and optimizers.

---

## ✅ Practice
- [ ] Code micrograd from scratch without looking
- [ ] Check your gradients against PyTorch
- [ ] Add `relu`, and use it instead of `tanh`
- [ ] Train the MLP on a 2D dataset like `sklearn.datasets.make_moons` (see `demo.ipynb` in the repo)
- [ ] Do the exercises notebook linked in the video description
