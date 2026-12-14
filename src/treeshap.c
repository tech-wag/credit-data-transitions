/* Path-dependent TreeSHAP (Lundberg et al., 2018/2020) for scikit-learn
 * HistGradientBoosting trees. Port of the reference recursive algorithm.
 * Node arrays are flattened per ensemble; trees[t] gives the root offset. */
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct { int d; double z, o, w; } PE;

static void extend_path(PE *up, int ud, double zf, double of, int fi) {
    up[ud].d = fi; up[ud].z = zf; up[ud].o = of; up[ud].w = (ud == 0) ? 1.0 : 0.0;
    for (int i = ud - 1; i >= 0; i--) {
        up[i + 1].w += of * up[i].w * (i + 1) / (double)(ud + 1);
        up[i].w = zf * up[i].w * (ud - i) / (double)(ud + 1);
    }
}

static void unwind_path(PE *up, int ud, int pi) {
    double of = up[pi].o, zf = up[pi].z, nop = up[ud].w;
    for (int i = ud - 1; i >= 0; i--) {
        if (of != 0) {
            double tmp = up[i].w;
            up[i].w = nop * (ud + 1) / ((i + 1) * of);
            nop = tmp - up[i].w * zf * (ud - i) / (double)(ud + 1);
        } else {
            up[i].w = (up[i].w * (ud + 1)) / (zf * (ud - i));
        }
    }
    for (int i = pi; i < ud; i++) { up[i].d = up[i + 1].d; up[i].z = up[i + 1].z; up[i].o = up[i + 1].o; }
}

static double unwound_sum(const PE *up, int ud, int pi) {
    double of = up[pi].o, zf = up[pi].z, nop = up[ud].w, total = 0;
    for (int i = ud - 1; i >= 0; i--) {
        if (of != 0) {
            double tmp = nop * (ud + 1) / ((i + 1) * of);
            total += tmp;
            nop = up[i].w - tmp * zf * ((ud - i) / (double)(ud + 1));
        } else {
            total += (up[i].w / zf) / ((ud - i) / (double)(ud + 1));
        }
    }
    return total;
}

typedef struct {
    const double *value, *count, *thr;
    const int *feat, *left, *right, *mgl, *leaf;
} Tree;

static void recurse(const Tree *T, int node, double *phi, const double *x, PE *parent, int ud,
                    double pz, double po, int pfi) {
    PE *up = parent + ud + 1;
    memcpy(up, parent, (ud + 1) * sizeof(PE));
    extend_path(up, ud, pz, po, pfi);
    if (T->leaf[node]) {
        for (int i = 1; i <= ud; i++) {
            double w = unwound_sum(up, ud, i);
            phi[up[i].d] += w * (up[i].o - up[i].z) * T->value[node];
        }
        return;
    }
    int f = T->feat[node];
    double xv = x[f];
    int goleft = isnan(xv) ? T->mgl[node] : (xv <= T->thr[node]);
    int hot = goleft ? T->left[node] : T->right[node];
    int cold = goleft ? T->right[node] : T->left[node];
    double hz = T->count[hot] / T->count[node], cz = T->count[cold] / T->count[node];
    double iz = 1, io = 1;
    int k;
    for (k = 0; k <= ud; k++) if (up[k].d == f) break;
    if (k != ud + 1) { iz = up[k].z; io = up[k].o; unwind_path(up, ud, k); ud -= 1; }
    recurse(T, hot, phi, x, up, ud + 1, hz * iz, io, f);
    recurse(T, cold, phi, x, up, ud + 1, cz * iz, 0, f);
}

/* X: n x m row-major. offsets: start index of each tree in the node arrays (ntrees).
 * out: n x m SHAP values (raw / log-odds scale), accumulated. */
void tree_shap(int n, int m, const double *X, int ntrees, const int *offsets,
               const double *value, const double *count, const double *thr, const int *feat,
               const int *left, const int *right, const int *mgl, const int *leaf,
               int maxdepth, double *out) {
    int psize = (maxdepth + 2) * (maxdepth + 3) / 2 + 8;
    PE *path = (PE *)malloc(sizeof(PE) * psize);
    for (int t = 0; t < ntrees; t++) {
        int o = offsets[t];
        Tree T = {value + o, count + o, thr + o, feat + o, left + o, right + o, mgl + o, leaf + o};
        for (int r = 0; r < n; r++) {
            recurse(&T, 0, out + (size_t)r * m, X + (size_t)r * m, path, 0, 1, 1, -1);
        }
    }
    free(path);
}
