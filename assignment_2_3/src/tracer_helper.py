import igl
import numpy as np
import numpy.linalg as la
import scipy.spatial as ds
from meshplot import plot

from fitting import compute_mesh_principal_curvatures

# Some libigl 2.6.x releases do not expose edge_topology (2.6.0 - 2.6.2) or rotate_vectors
# (2.6.0, 2.6.1) in Python. We use igl when available and an equivalent numpy port otherwise.
def _edge_topology_numpy(V, F):
    '''
    Numpy port of libigl's edge_topology (igl/edge_topology.cpp).
    Returns EV (#E x 2), FE (#F x 3), EF (#E x 2) with the same values as igl.
    '''
    F = np.asarray(F, dtype=np.int64)
    nF = len(F)
    a = F.reshape(-1)                          # F(f, i)
    b = np.roll(F, -1, axis=1).reshape(-1)     # F(f, (i+1) % 3)
    v1, v2 = np.minimum(a, b), np.maximum(a, b)
    fi = np.repeat(np.arange(nF), 3)
    ci = np.tile(np.arange(3), nF)
    order = np.lexsort((ci, fi, v2, v1))       # same order as std::sort on (v1, v2, f, i)
    v1, v2, fi, ci = v1[order], v2[order], fi[order], ci[order]
    # Runs of identical edges; within a run, entries are paired two by two.
    new_run = np.ones(len(v1), dtype=bool)
    new_run[1:] = (v1[1:] != v1[:-1]) | (v2[1:] != v2[:-1])
    run_start = np.flatnonzero(new_run)
    run_len = np.diff(np.append(run_start, len(v1)))
    rank = np.arange(len(v1)) - np.repeat(run_start, run_len)
    edges_per_run = (run_len + 1) // 2
    first_edge = np.concatenate(([0], np.cumsum(edges_per_run)[:-1]))
    eid = np.repeat(first_edge, run_len) + rank // 2
    nE = int(edges_per_run.sum())
    EV = np.full((nE, 2), -1, dtype=np.int64)
    EF = np.full((nE, 2), -1, dtype=np.int64)
    FE = np.full((nF, 3), -1, dtype=np.int64)
    EV[eid, 0] = v1; EV[eid, 1] = v2
    FE[fi, ci] = eid
    side = rank % 2
    EF[eid[side == 0], 0] = fi[side == 0]
    EF[eid[side == 1], 1] = fi[side == 1]
    # First face is the one on the left of the edge (oriented EV0 -> EV1).
    Ff = F[EF[:, 0]]
    keep = np.any((Ff == EV[:, [0]]) & (np.roll(Ff, -1, axis=1) == EV[:, [1]]), axis=1)
    EF[~keep] = EF[~keep][:, ::-1]
    return EV, FE, EF

def _rotate_vectors_numpy(V, A, B1, B2):
    '''
    Numpy port of libigl's rotate_vectors (igl/rotate_vectors.cpp): rotate each row of V
    by angle A in the plane spanned by the orthonormal vectors B1, B2.
    '''
    V, B1, B2 = (np.asarray(x, dtype=float) for x in (V, B1, B2))
    A = np.asarray(A, dtype=float).reshape(-1)
    n = np.linalg.norm(V, axis=1)
    a = np.arctan2(np.sum(V * B2, axis=1), np.sum(V * B1, axis=1)) + A
    return (n * np.cos(a))[:, None] * B1 + (n * np.sin(a))[:, None] * B2

def edge_topology(V, F):
    if hasattr(igl, "edge_topology"):
        return igl.edge_topology(V, F)
    return _edge_topology_numpy(V, F)

def rotate_vectors(V, A, B1, B2):
    if hasattr(igl, "rotate_vectors"):
        return igl.rotate_vectors(V, A, B1, B2)
    return _rotate_vectors_numpy(V, A, B1, B2)

class Mesh():
    def __init__(self, *args):
        '''
        Inputs:
        - filename : str
            Path to mesh file.
        '''
        if isinstance(args[0], str):
            # Build vertices and faces from file
            self.V, self.F = igl.read_triangle_mesh(args[0])
            self.build()
        elif len(args)==2:
            self.V = args[0]
            self.F = args[1]
            self.build()

    def build(self):
        # Calculate principal curvatures
        self.K1, self.K2, self.V1, self.V2  = compute_mesh_principal_curvatures(self.V, self.F)
        # np.linalg.eig returns complex arrays (numpy >= 2.5, or whenever one vertex has a complex
        # eigenvalue pair due to round-off). The shape operator has real eigenvalues, so keep the real part.
        self.K1, self.K2, self.V1, self.V2 = (np.real(x) for x in (self.K1, self.K2, self.V1, self.V2))

        # Calculate normals
        self.N = igl.per_vertex_normals(self.V, self.F)

        # Build topology
        self.edge_vertices, self.face_edges, self.edge_faces = edge_topology(self.V,self.F)

        # Build KDTree for topologic queries
        self.kd_tree = ds.KDTree(self.V)
    
    def get_closest_vertices(self, point, numNeighbors):
        return self.kd_tree.query(point,numNeighbors) 

    def get_closest_mesh_point(self, point):
        # libigl >= 2.6 needs an (n, 3) query and no longer squeezes a single-point result
        D,F,P = igl.point_mesh_squared_distance(np.array(point, dtype=float, ndmin=2), self.V, self.F)
        return np.squeeze(F), np.squeeze(P)

def rotate_vector(v, ang, v1, v2, n):
    # Work on copies: v1, v2 can be rows of the mesh's V1/V2 arrays, which the in-place operations
    # below would otherwise modify, making each traced curve depend on the curves traced before it.
    if v is v1:
        v = v1 = np.array(v1, dtype=float)
    else:
        v1 = np.array(v1, dtype=float)
    v2 = np.array(v2, dtype=float)
    v1 /= la.norm(v1, axis = -1)
    v2 /= la.norm(v2, axis = -1)
    sign = np.sign(np.dot(np.cross(v1, v2), n.transpose()))
    v2 *= sign * -1

    # libigl >= 2.6 needs a 1D angle array and returns (1, 3) instead of (3,)
    v_arr = rotate_vectors(np.array(v, ndmin=2), np.array(ang, dtype=float).reshape(-1), np.array(v1, ndmin=2), np.array(v2, ndmin=2))
    return np.squeeze(v_arr)  
