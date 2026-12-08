import math
import torch
import numpy as np
import networkx as nx
from torch_geometric.utils import to_networkx
from torch_geometric.data import Data, Batch
from collections import Counter

class MCTSNode:
    def __init__(self, nodes, parent=None):
        self.nodes = set(nodes)
        self.parent = parent
        self.children = []
        self.visits = 0
        self.value_sum = 0.0
        self.c_puct = 10.0
        
    @property
    def Q(self):
        return self.value_sum / self.visits if self.visits > 0 else 0.0

    def UCT(self):
        if self.visits == 0:
            return float('inf')
        parent_visits = self.parent.visits if self.parent else self.visits
        # Standard Upper Confidence Bound for Trees (UCT)
        return self.Q + self.c_puct * math.sqrt(math.log(parent_visits) / self.visits)

class SubGraphXExplainer:
    def __init__(self, model, num_classes, max_steps=100, min_subgraph_size=5, num_rollouts=10, c_puct=10.0, expand_atoms=14):
        self.model = model
        self.num_classes = num_classes
        self.max_steps = max_steps
        self.min_subgraph_size = min_subgraph_size
        self.num_rollouts = num_rollouts
        self.c_puct = c_puct
        self.expand_atoms = expand_atoms

    @torch.no_grad()
    def _evaluate_subgraphs(self, data, node_subsets, target_class):
        self.model.eval()
        device = data.x.device
        
        if not node_subsets:
            return []
            
        data_list = []
        for subset in node_subsets:
            mask = torch.zeros(data.num_nodes, dtype=torch.bool, device=device)
            mask[list(subset)] = True
            
            x_masked = data.x.clone()
            x_masked[~mask] = 0.0
            
            masked_data = Data(
                x=x_masked, 
                edge_index=data.edge_index, 
                edge_attr=getattr(data, 'edge_attr', None)
            )
            data_list.append(masked_data)
            
        batch = Batch.from_data_list(data_list)
        logits = self.model(batch.x, batch.edge_index, edge_attr=batch.edge_attr, batch=batch.batch)
        
        if logits.shape[-1] == 1:
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            scores = (1.0 - probs) if target_class == 0 else probs
            return scores.tolist()
        else:
            probs = torch.softmax(logits, dim=-1)
            return probs[:, target_class].cpu().numpy().tolist()

    def _estimate_shapley(self, data, subgraph_nodes, target_class):
        all_nodes = set(range(data.num_nodes))
        excluded_nodes = list(all_nodes - subgraph_nodes)
        
        coalitions = []
        for _ in range(self.num_rollouts):
            # Author's MC Shapley implementation logic
            k = np.random.randint(0, len(excluded_nodes) + 1) if excluded_nodes else 0
            coalition = set(np.random.choice(excluded_nodes, k, replace=False)) if k > 0 else set()
                
            coalitions.append(subgraph_nodes.union(coalition))
            coalitions.append(coalition)
            
        scores = self._evaluate_subgraphs(data, coalitions, target_class)
        
        shapley_value = 0.0
        for i in range(self.num_rollouts):
            shapley_value += (scores[2*i] - scores[2*i + 1])
            
        return shapley_value / max(1, self.num_rollouts)

    def _get_candidate_children(self, G, current_nodes):
        """Author's exact degree-based expansion heuristic."""
        sub_g = G.subgraph(current_nodes).copy()
        
        if len(current_nodes) <= self.min_subgraph_size:
            return []
            
        # Sort nodes by degree (high to low) to prioritize structural anchors
        node_degrees = sorted(dict(sub_g.degree()).items(), key=lambda x: x[1], reverse=False)
        expand_nodes = [n for n, d in node_degrees][:self.expand_atoms]
            
        candidates = []
        for node in expand_nodes:
            subgraph_coalition = current_nodes - {node}
            
            # Ensure connectivity
            components = list(nx.connected_components(G.subgraph(subgraph_coalition)))
            if not components:
                continue
                
            main_sub = max(components, key=len)
            candidates.append(set(main_sub))
            
        # Filter duplicates
        unique_candidates = []
        seen = set()
        for cand in candidates:
            cand_tuple = tuple(sorted(cand))
            if cand_tuple not in seen:
                seen.add(cand_tuple)
                unique_candidates.append(cand)
                
        return unique_candidates

    def explain(self, data, target_class=None):
        if target_class is None:
            with torch.no_grad():
                batch = torch.zeros(data.num_nodes, dtype=torch.long, device=data.x.device)
                logits = self.model(data.x, data.edge_index, edge_attr=getattr(data, 'edge_attr', None), batch=batch)
                if logits.shape[-1] == 1:
                    target_class = 1 if torch.sigmoid(logits).item() > 0.5 else 0
                else:
                    target_class = logits.argmax(dim=-1).item()
                
        G = to_networkx(data, to_undirected=True)
        all_nodes = set(range(data.num_nodes))
        
        root = MCTSNode(all_nodes)
        root.c_puct = self.c_puct
        state_map = {tuple(sorted(all_nodes)): root}
        
        for _ in range(self.max_steps):
            curr = root
            path = [curr]
            
            # Selection
            while curr.children:
                curr = max(curr.children, key=lambda n: n.UCT())
                path.append(curr)
                
            # Expansion
            if len(curr.nodes) > self.min_subgraph_size:
                candidates = self._get_candidate_children(G, curr.nodes)
                for cand in candidates:
                    cand_key = tuple(sorted(cand))
                    if cand_key not in state_map:
                        child = MCTSNode(cand, parent=curr)
                        child.c_puct = self.c_puct
                        state_map[cand_key] = child
                        curr.children.append(child)
                    else:
                        # Map to existing state to prevent redundant rollouts
                        curr.children.append(state_map[cand_key])
                        
                if curr.children:
                    curr = max(curr.children, key=lambda n: n.UCT())
                    path.append(curr)
                    
            # Simulation (Shapley payout)
            shapley_value = self._estimate_shapley(data, curr.nodes, target_class)
            
            # Backpropagation
            for node in path:
                node.visits += 1
                node.value_sum += shapley_value
                
        # Deterministic continuous score projection
        # Combine Q-value with structural MCTS visit frequency to break exact ties natively
        mask = np.zeros(data.num_nodes, dtype=np.float32)
        node_visits = np.zeros(data.num_nodes, dtype=np.float32)
        
        for n in state_map.values():
            if n.visits > 0:
                for u in n.nodes:
                    node_visits[u] += n.visits
                    if n.Q > mask[u]:
                        mask[u] = n.Q
                        
        # Tie-breaker: If two nodes share the max Q-value, the one explored more often by UCT wins.
        # Scaled to 1e-4 so it only affects ties and doesn't override base Q-values.
        mask += (node_visits / max(1, node_visits.max())) * 1e-4
        
        # When plotting these evaluated boundaries later, 
        # restrict the Jaccard and AUROC limits exactly to 1.0.
        return mask, max(state_map.values(), key=lambda n: n.Q).Q