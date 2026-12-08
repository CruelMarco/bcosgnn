import dgl
import torch
from torch_geometric.utils import to_dgl

def convert_pyg_to_dgl(pyg_batch):
    """
    Converts a PyTorch Geometric Batch object to a DGL batched graph.
    Assumes node features are in `x` and labels are in `y`.
    """
    # to_dgl creates a DGLGraph from PyG Data. But it doesn't preserve batches easily if not careful.
    # We can unbatch PyG first, convert, then batch in DGL.
    data_list = pyg_batch.to_data_list()
    dgl_graphs = []
    for data in data_list:
        if data.edge_index is not None and data.edge_index.size(1) > 0:
            g = dgl.graph((data.edge_index[0], data.edge_index[1]), num_nodes=data.num_nodes)
        else:
            g = dgl.graph(([], []), num_nodes=data.num_nodes)
        
        g.ndata['x'] = data.x
        if hasattr(data, 'y') and data.y is not None:
            g.ndata['y'] = data.y.repeat(data.num_nodes)

        # Transfer edge attributes for GINE models
        if hasattr(data, 'edge_attr') and data.edge_attr is not None:
            g.edata['edge_attr'] = data.edge_attr
            
        # Some SUNNY-GNN internals need _ID
        g.ndata['_ID'] = torch.arange(data.num_nodes)
        dgl_graphs.append(g)
        
    return dgl.batch(dgl_graphs)
