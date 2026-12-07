pub mod tensor;
pub mod ops;
pub mod tensor_tape;
pub mod python;
pub mod attention;

#[derive(Clone, Copy, Debug)]
pub enum Op {
    Leaf,
    Add(usize, usize),
    Mul(usize, usize),
    Tanh(usize),
}

#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub data: f64,
    pub grad: f64,
    pub op: Op,
}

#[derive(Default)]
pub struct Tape {
    nodes: Vec<Node>,
}

impl Tape {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    pub fn leaf(&mut self, v: f64) -> usize {
        self.nodes.push(Node {
            data: v,
            grad: 0.0,
            op: Op::Leaf,
        });
        self.nodes.len() - 1
    }

    pub fn add(&mut self, a: usize, b: usize) -> usize {
        let v = self.nodes[a].data + self.nodes[b].data;
        self.nodes.push(Node {
            data: v,
            grad: 0.0,
            op: Op::Add(a, b),
        });
        self.nodes.len() - 1
    }

    pub fn mul(&mut self, a: usize, b: usize) -> usize {
        let v = self.nodes[a].data * self.nodes[b].data;
        self.nodes.push(Node {
            data: v,
            grad: 0.0,
            op: Op::Mul(a, b),
        });
        self.nodes.len() - 1
    }

    pub fn tanh(&mut self, a: usize) -> usize {
        let v = self.nodes[a].data.tanh();
        self.nodes.push(Node {
            data: v,
            grad: 0.0,
            op: Op::Tanh(a),
        });
        self.nodes.len() - 1
    }

    pub fn value(&self, i: usize) -> f64 {
        self.nodes[i].data
    }
    pub fn grad(&self, i: usize) -> f64 {
        self.nodes[i].grad
    }

    pub fn zero_grad(&mut self) {
        for n in &mut self.nodes {
            n.grad = 0.0;
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn backward(&mut self, root: usize) {
        self.nodes[root].grad = 1.0;
        // Traverse in reverse: nodes are created in topological order.
        for i in (0..self.nodes.len()).rev() {
            let g = self.nodes[i].grad;
            if g == 0.0 {
                continue;
            } // Prune sparse graphs; this is inexpensive for small graphs.
            match self.nodes[i].op {
                Op::Leaf => {}
                Op::Add(a, b) => {
                    self.nodes[a].grad += g; // Read the copied op before writing, to satisfy borrowing rules.
                    self.nodes[b].grad += g;
                }
                Op::Mul(a, b) => {
                    let (da, db) = (self.nodes[a].data, self.nodes[b].data);
                    self.nodes[a].grad += g * db;
                    self.nodes[b].grad += g * da;
                }
                Op::Tanh(a) => {
                    let y = self.nodes[i].data;
                    self.nodes[a].grad += g * (1.0 - y * y);
                }
            }
        }
    }
}
pub mod inference;
pub mod fast_inference;
