# Graph Neural Network (GCN) for Node Classification

This project implements a **Graph Convolutional Network (GCN)** using PyTorch Geometric for node classification on a citation network dataset from the **Planetoid benchmark suite (Cora dataset)**.

---

## Dataset Description

The dataset is a **citation network of scientific papers**, where:

- **Nodes represent research papers**
- **Edges represent citation relationships between papers**
- If paper A cites paper B, an edge connects them in the graph

### Cora Dataset Statistics

-  ~2,700 scientific papers (nodes)
-  ~5,400 citation links (edges)
-  Each paper is represented using a **bag-of-words feature vector**
-  Feature size: **1,433 unique words**
-  Task: classify each paper into **one of 7 classes (research topics)**

Each node contains:
- A binary vector indicating the presence/absence of words in the paper
- A label corresponding to its research category

---

## Model Architecture

A simple **2-layer Graph Convolutional Network (GCN)** is used:

- First GCN layer: aggregates information from immediate neighbors (1-hop)
- Second GCN layer: extends aggregation to 2-hop neighborhood
- Final layer: outputs class probabilities for each node

This allows the model to learn both:
- Content information (paper features)
- Structural information (citation graph)

---

## Performance

For the Cora dataset:

-  Standard **GCN baseline accuracy:** ~**80–82%**
-  This represents the expected performance limit of a simple 2-layer GCN

###  Achieved Result

- **Test Accuracy:** ~**80.40%**

This indicates that the implementation successfully reaches the standard benchmark performance.
