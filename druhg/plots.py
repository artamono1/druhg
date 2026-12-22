# -*- coding: utf-8 -*-
# Author: Pavel Artamonov
# License: 3-clause BSD

import datetime
import logging

import numpy as np

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from warnings import warn

# 'bright' - gray
_palette = [(0.00784313725490196, 0.24313725490196078, 1.0),
(1.0, 0.48627450980392156, 0.0),
(0.10196078431372549, 0.788235294117647, 0.2196078431372549),
(0.9098039215686274, 0.0, 0.043137254901960784),
(0.5450980392156862, 0.16862745098039217, 0.8862745098039215),
(0.6235294117647059, 0.2823529411764706, 0.0),
(0.9450980392156862, 0.2980392156862745, 0.7568627450980392),
(1.0, 0.7686274509803922, 0.0),
(0.0, 0.8431372549019608, 1.0),
]


# Quantity slider scale is log10(qty) ** power.
# 1 is a pure logarithm, bigger values give more room to the big quantities.
_QTY_SCALE_POWER = 1.5


def _qty_range_slider(ax, positions, **kwargs):
    """RangeSlider over `positions`, where the first and the last ones mean 'off'."""
    from matplotlib.widgets import RangeSlider

    class QtyRangeSlider(RangeSlider):
        # Each handle can only reach the 'off' position of its own end.
        def _min_in_bounds(self, val):
            return super()._min_in_bounds(min(val, positions[-2]))

        def _max_in_bounds(self, val):
            return super()._max_in_bounds(max(val, positions[1]))

    return QtyRangeSlider(ax, "Qty", valmin=positions[0], valmax=positions[-1],
                          valstep=positions, orientation="vertical", **kwargs)


class UF(object): # shadows _druhg_unionfind
    def __init__(self, parents_arr, size):
        self.parent = parents_arr
        self.p_size = size

    def get_offset(self):
        return self.p_size + 1


class ClusterTree(object):
    def __init__(self, uf_arr, data_arr, values_arr=None, sizes_arr=None, clusters_arr=None, mst_pairs=None,
                 num_edges_=0,
                 interactive=False,
                 mst_time=None, num_pure_edges=0, num_bulks=None, size_range=None):
        self._U = UF(uf_arr, len(data_arr))
        self._raw_data = data_arr
        self._values_arr = [-1., 0] if values_arr is None else values_arr
        self._has_values_arr = not (values_arr is None)
        self._num_edges = num_edges_ if num_edges_ > 0 else len(uf_arr)//2 - 1
        self._sizes_arr = sizes_arr
        self._clusters_arr = clusters_arr
        self._mst_time = mst_time
        self._num_pure_edges = 0 if num_pure_edges is None else int(num_pure_edges)
        self._num_bulks = num_bulks

        self._static_labels = None

        self._mst_pairs = mst_pairs # TODO: rebuild it if null?
        self._sum_coords = None

        self.clusters_elder_ = None # np.zeros(len(self._raw_data), int)
        self.clusters_depth_ = None # np.zeros(len(self._raw_data), int)

        self.clusters_sum_edges_ = None # np.zeros(len(self._raw_data), np.double)
        self.clusters_cumsum_edges_ = None # np.zeros(len(self._raw_data), np.double)
        self.clusters_cumsum_heights_ = None # np.zeros(len(self._raw_data), int)

        self.clusters_pallete_ = np.zeros(len(self._raw_data), (np.double, 4))
        self.node_colors_ = np.zeros(len(self._raw_data), (np.double, 4))
        self.core_colors_ = None
        self.scat_ = None
        self.quiver_ = None
        self.quiver_colors_ = None
        self.annotation_ = None
        self.outlier_color_ = None
        self._timer_text = None
        self._num_labels = 0
        self._num_unlabeled = 0
        self._counted_range = None

        self.qty_slider = None
        self._size_range = size_range
        self._qty_pos = None
        self._stats_text = None
        self._stats_artists = []
        self._run_visible = False
        self._last_drawn = None
        self._plot_timer = None
        self._plot_busy = False
        self._plot_pending = False
        self.core_scat_ = None
        self._edge_src = None
        self._edge_dst = None

    def decrease_dimensions(self):
        raw = np.asarray(self._raw_data)
        n_features = 1 if raw.ndim == 1 else raw.shape[1]
        if n_features > 2:
            # Get a 2D projection; if we have a lot of dimensions use PCA first
            if n_features > 32:
                data_for_projection = PCA(n_components=32).fit_transform(raw)
            else:
                data_for_projection = raw

            projection = TSNE().fit_transform(data_for_projection)
        elif n_features == 2:
            projection = np.asarray(raw, dtype=np.float64).copy()
        else:
            values = np.asarray(raw, dtype=np.float64).reshape(-1, 1)
            projection = np.pad(values, ((0, 0), (0, 1)))

        return projection

    def get_cluster(self, e, top_dis, range_size):
        ret_index = -1
        ret_depth = -1
        ret_outlier = -1

        offset = self._U.get_offset()
        while self._U.parent[e] != 0:
            ret_depth += 1
            p = self._U.parent[e]
            pc = p - offset

            if self._sizes_arr[pc] > range_size[1]:
                break
            if self._has_values_arr and top_dis < self._values_arr[pc]:
                break
            if self._clusters_arr[pc] < 0:  # it is a cluster
                if range_size[0] <= self._sizes_arr[pc]:
                    ret_index = pc
            elif ret_index < 0:
                ret_outlier = pc
            e = p

        return ret_index, ret_depth, ret_outlier

    def _avg_color(self, colora, colorb):
        color = (colora + colorb) / 2.
        return color

    def _plot_edges(self, ax, pos, node_colors, top_dis):
        try:
            logging.getLogger('matplotlib').setLevel(logging.WARNING)
        except ImportError:
            raise ImportError('You must install the matplotlib library to plot the minimum spanning tree.')

        if self._edge_src is None:
            num_edges = self._num_edges
            pairs = np.asarray(self._mst_pairs)
            a = np.asarray(pairs[0:2 * num_edges:2])
            b = np.asarray(pairs[1:2 * num_edges:2])
            same = a == b
            if np.any(same):
                n_valid = int(np.argmax(same))
                a = a[:n_valid]
                b = b[:n_valid]
            self._edge_src = a
            self._edge_dst = b

        a = self._edge_src
        b = self._edge_dst
        n_valid = a.shape[0]

        if self.quiver_ is None:
            start = pos[a]
            end = pos[b]
            self.quiver_ = ax.quiver(start[:, 0], start[:, 1],
                                     end[:, 0] - start[:, 0], end[:, 1] - start[:, 1],
                                     angles='xy', scale_units='xy', scale=1)

        if n_valid == 0:
            return

        if self.quiver_colors_ is None or self.quiver_colors_.shape[0] < n_valid:
            self.quiver_colors_ = np.zeros((n_valid, 4), np.double)

        colors = self.quiver_colors_[:n_valid]
        np.add(node_colors[a], node_colors[b], out=colors)
        colors *= 0.5
        colors[:, 3] *= 0.75
        if self._has_values_arr and n_valid:
            colors[np.asarray(self._values_arr[:n_valid]) >= top_dis, 3] = 0.
        self.quiver_.set_color(colors)

    def convert_labels_to_colors(self, palette, base_node_alpha):
        different_colors = len(palette)
        num_points = len(self._static_labels)
        for i in range(0, num_points):
            lbl = self._static_labels[i]
            if lbl < 0:
                self.clusters_pallete_[i] = self.outlier_color_
            else:
                new_col = palette[lbl % different_colors]
                self.clusters_pallete_[i][0] = new_col[0]
                self.clusters_pallete_[i][1] = new_col[1]
                self.clusters_pallete_[i][2] = new_col[2]
                self.clusters_pallete_[i][3] = base_node_alpha

    def bg_colors_and_pallete(self, palette, base_node_alpha):
        # посчитаем 'вес' каждого узла,
        # для определиния яркости точек и сбалансированности кластеров
        offset_const = self._U.get_offset()
        different_colors = len(palette)
        num_points = len(self._raw_data)
        size_uf = len(self._U.parent)
        slider_sizes_bg = np.zeros(num_points + 1)
        for i in range(num_points+1, size_uf):
            if self._U.parent[i] == 0:
                # ! протестировать
                continue

            cc = i - offset_const
            pc = self._U.parent[i] - offset_const

            if self._clusters_arr[pc] < 0: # it is a cluster
                slider_sizes_bg[self._sizes_arr[pc]] += 1

            depth = self.clusters_depth_[cc]
            if depth == 0:
                depth = 1
                self.clusters_depth_[cc] = 1
                self.clusters_elder_[cc] = i

            pc_depth = self.clusters_depth_[pc]
            if pc_depth < depth + 1:
                elder = self.clusters_elder_[cc]
                self.clusters_elder_[pc] = elder

                new_col = palette[elder % different_colors]

                self.clusters_pallete_[pc][0] = new_col[0]
                self.clusters_pallete_[pc][1] = new_col[1]
                self.clusters_pallete_[pc][2] = new_col[2]
                self.clusters_pallete_[pc][3] = base_node_alpha

                pc_depth = depth
            else:
                self.clusters_pallete_[pc] = self.clusters_pallete_[cc]
            self.clusters_depth_[pc] = pc_depth + 1

            edge_weight = self._values_arr[cc] if self._values_arr is not None else 1.

            self.clusters_sum_edges_[cc] += edge_weight
            self.clusters_sum_edges_[pc] += self.clusters_sum_edges_[cc]

            self.clusters_cumsum_edges_[cc] += edge_weight*self._sizes_arr[cc]
            self.clusters_cumsum_edges_[pc] += self.clusters_cumsum_edges_[cc]

            self.clusters_cumsum_heights_[cc] += self._sizes_arr[cc]
            self.clusters_cumsum_heights_[pc] += self.clusters_cumsum_heights_[cc]


        for i in range(0, num_points+1):
            if slider_sizes_bg[i] == 0: # making more visible on the axis
                slider_sizes_bg[i] = np.nan
        return slider_sizes_bg

    def _clusters_for_all_points(self, top_dis, range_size):
        n = len(self._raw_data)
        offset = self._U.get_offset()
        parent = np.asarray(self._U.parent)
        sizes = np.asarray(self._sizes_arr)
        clusters_arr = np.asarray(self._clusters_arr)
        has_values = self._has_values_arr
        values = np.asarray(self._values_arr) if has_values else None
        lo, hi = range_size[0], range_size[1]

        ret_index = np.full(n, -1, dtype=np.intp)
        ret_depth = np.full(n, -1, dtype=np.intp)
        ret_outlier = np.full(n, -1, dtype=np.intp)

        cur_parent = np.array(parent[:n], copy=True)
        walking = cur_parent != 0
        while np.any(walking):
            idx = np.flatnonzero(walking)
            p = cur_parent[idx]
            pc = p - offset
            ret_depth[idx] += 1

            stop = sizes[pc] > hi
            if has_values:
                stop |= top_dis < values[pc]
            cont = ~stop
            walking[idx] = False
            if not np.any(cont):
                continue

            idx_c = idx[cont]
            pc_c = pc[cont]
            is_cluster = clusters_arr[pc_c] < 0
            take = is_cluster & (sizes[pc_c] >= lo)
            ret_index[idx_c[take]] = pc_c[take]
            take_out = (~is_cluster) & (ret_index[idx_c] < 0)
            ret_outlier[idx_c[take_out]] = pc_c[take_out]

            next_p = parent[p[cont]]
            cur_parent[idx_c] = next_p
            walking[idx_c] = next_p != 0

        return ret_index, ret_depth, ret_outlier

    def dynamic_labeling_and_coloring(self, top_dis, range_size):
        # Цвет кластера определяется лейблом самой глубокой ноды, тогда при соединении будет эффект поглощения
        # альфа точки равна 1 для самой глубокой ноды, последние выбросы будут самыми прозрачными
        min_node_alpha = 0.5
        max_node_alpha = 1.
        plus_core_alpha = 0.25
        alpha_span = max_node_alpha - min_node_alpha

        ret_index, ret_depth, ret_outlier = self._clusters_for_all_points(top_dis, range_size)
        cc = self.node_colors_
        pal = self.clusters_pallete_
        depths = self.clusters_depth_

        clustered = np.flatnonzero(ret_index >= 0)
        self._num_labels = len(np.unique(ret_index[clustered]))
        self._num_unlabeled = len(ret_index) - clustered.size
        self._counted_range = tuple(range_size)
        if clustered.size:
            pc = ret_index[clustered]
            color = pal[pc]
            cluster_depth = depths[pc].astype(np.double, copy=False)
            point_depth = ret_depth[clustered].astype(np.double, copy=False)
            coef = min_node_alpha + (point_depth * point_depth) * alpha_span / (1. + cluster_depth * cluster_depth)
            coef3 = coef[:, None]
            cc[clustered, :3] = np.clip(1. - coef3 * (1. - color[:, :3]), 0., 1.)
            cc[clustered, 3] = color[:, 3]
            if self.core_color is not None:
                core = np.asarray(self.core_color, dtype=np.double)
                ccoef = coef + plus_core_alpha
                self.core_colors_[clustered, :3] = np.clip(1. - ccoef[:, None] * (1. - core[:3]), 0., 1.)
                self.core_colors_[clustered, 3] = core[3]

        outliers = np.flatnonzero(ret_index < 0)
        if outliers.size:
            color = np.asarray(self.outlier_color_, dtype=np.double)
            out_pc = ret_outlier[outliers]
            coef = np.ones(outliers.size, dtype=np.double)
            has_out = out_pc >= 0
            if np.any(has_out):
                cd = depths[out_pc[has_out]].astype(np.double, copy=False)
                pd = ret_depth[outliers][has_out].astype(np.double, copy=False)
                coef[has_out] = min_node_alpha + (pd * pd) * alpha_span / (1. + cd * cd)
            coef3 = coef[:, None]
            cc[outliers, :3] = np.clip(coef3 * color[:3] + 1. - coef3, 0., 1.)
            cc[outliers, 3] = color[3]
            if self.core_color is not None:
                core = np.asarray(self.core_color, dtype=np.double)
                ccoef = coef + plus_core_alpha
                self.core_colors_[outliers, :3] = np.clip(ccoef[:, None] * core[:3] + 1. - ccoef[:, None], 0., 1.)
                self.core_colors_[outliers, 3] = core[3]

        return self.node_colors_, self.core_colors_

    def _hint_text(self, ind, range_):
        pc, point_depth, outlier_pc = self.get_cluster(ind, np.inf, range_)
        clustered = pc >= 0
        if not clustered:
            pc = outlier_pc

        status = 'clustered' if clustered else 'outlier'
        lines = ['point %d · %s' % (ind, status)]

        joined = None
        parent = self._U.parent[ind]
        if self._has_values_arr and parent != 0:
            joined = self._values_arr[parent - self._U.get_offset()]

        if pc >= 0:
            point_bits = []
            if joined is not None:
                point_bits.append('joined {:.4f}'.format(joined))
            if clustered:
                point_bits.append('depth %d/%d' % (point_depth, self.clusters_depth_[pc]))
            if point_bits:
                lines.append(' · '.join(point_bits))
            lines.append('')
            kind = 'cluster' if clustered else 'group'
            lines.append('%s %d · %d points' % (kind, pc, self._sizes_arr[pc]))
            if self._has_values_arr:
                lines.append('formed {:.4f}'.format(self._values_arr[pc]))
        elif joined is not None:
            lines.append('joined {:.4f}'.format(joined))

        return '\n'.join(lines)

    def on_pick(self, event):
        annotation_visible = self.annotation_.get_visible()

        if event.inaxes == self.axs[0,0]:
            if annotation_visible and self.annotation_.get_tightbbox().contains(event.x, event.y):
                if event.button!=1:
                    # right click inside annotation = dismiss
                    self.annotation_.set_visible(False)
                    self.fig.canvas.draw_idle()
                return

            is_contained, annotation_index = self.scat_.contains(event)
            if is_contained:
                point_loc = self.scat_.get_offsets()[annotation_index['ind'][0]]
                self.annotation_.xy = point_loc
                ind = annotation_index['ind'][0]
                range_ = self._qty_range()
                self.annotation_.set_text(self._hint_text(ind, range_))
                self.annotation_.set_visible(True)
                self.fig.canvas.draw_idle()
                return
        if annotation_visible:
            self.annotation_.set_visible(False)
            self.fig.canvas.draw_idle()


    def _set_qty_positions(self):
        """Log scale of the quantity slider for quantities 1..N and the upper 'off' as N+1.

        The smallest cluster has 2 points, so 1 is the lower 'off'.
        """
        num_points = len(self._raw_data)
        scale = np.log10(np.arange(1, num_points + 1)) ** _QTY_SCALE_POWER
        span = scale[-1]
        pad = max(0.08 * span, 0.1)
        self._qty_pos = np.append(scale, span + pad)

    def _initial_qty_limits(self):
        """Start from the labeling limits, so the plot opens with the same clusters as `labels_`."""
        num_points = len(self._raw_data)
        if self._size_range is None:
            lo, hi = int(np.sqrt(num_points)), int(num_points / 2 + 1)
        else:
            lo, hi = self._size_range
        if lo < 1 or lo > num_points:  # labeling ignores such limits
            lo = 1
        if hi <= 1 or hi >= num_points:
            hi = num_points + 1
        return lo, hi

    def _qty_limits(self):
        """Limits under the handles, where 1 and N+1 are 'off'."""
        v1, v2 = self.qty_slider.val
        return int(np.argmin(np.abs(self._qty_pos - v1))) + 1, int(np.argmin(np.abs(self._qty_pos - v2))) + 1

    def _qty_range(self):
        """Selected cluster sizes."""
        if self.qty_slider is None:
            return 0, np.inf
        lo, hi = self._qty_limits()
        return lo, min(hi, len(self._raw_data))

    def _update_qty_text(self):
        """Limits under the slider with the amount of labels above and the unlabeled share below."""
        num_points = len(self._raw_data)
        lo, hi = self._qty_limits()
        labels, unlabeled = '...', '...'
        if self._counted_range == self._qty_range():  # otherwise the plot is not updated yet
            labels = '%d label%s' % (self._num_labels, '' if self._num_labels == 1 else 's')
            unlabeled = '%.1f%% unlabeled' % (100. * self._num_unlabeled / num_points)
        self.qty_slider.valtext.set_text('%s\n(%s, %s)\n%s' % (
            labels, 'off' if lo == 1 else lo, 'off' if hi > num_points else hi, unlabeled))

    def _draw_qty_marks(self, ax):
        """Mark 1-2-5 quantities of every decade, where they fit, and both 'off' positions."""
        num_points = len(self._raw_data)
        pos = self._qty_pos
        min_gap = 0.04 * (pos[-1] - pos[0])  # keeps labels from overlapping

        major = [1, num_points, num_points + 1]
        decades = [10 ** i for i in range(len(str(num_points)))]
        for m in (1, 5, 2):  # by importance
            for qty in (m * decade for decade in decades):
                if qty < num_points and np.abs(pos[np.subtract(major, 1)] - pos[qty - 1]).min() >= min_gap:
                    major.append(qty)
        labels = ['off' if qty in (1, num_points + 1) else str(qty) for qty in major]

        # room around the 'off' positions, otherwise a handle on the very edge is hard to grab
        margin = (pos[-1] - pos[-2]) / 4
        ax.set_ylim(pos[0] - margin, pos[-1] + margin)
        ax.set_axis_on()  # the slider hides it
        ax.set_facecolor(self.fig.get_facecolor())
        ax.grid(False)
        ax.xaxis.set_visible(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.yaxis.tick_right()
        ax.set_yticks(pos[np.subtract(major, 1)], labels)
        ax.tick_params(axis='y', labelsize=7)
        ax.axhline(pos[-2], color=self.outlier_color_, linewidth=0.5, alpha=0.2)

        # the title goes above the numbers of the scale
        self.qty_slider.label.set_text('Log(qty)')
        self.qty_slider.label.set_position((1.0, 1.02))
        self.qty_slider.label.set_horizontalalignment('left')
        self.qty_slider.label.set_fontsize(9)

        # room for three lines of text below the slider
        box = ax.get_position()
        ax.set_position([box.x0, box.y0 + 0.055, box.width, box.height - 0.055])
        self.qty_slider.valtext.set_fontsize(9)

    def on_key_press(self, event):
        if self.qty_slider is None:
            return
        lo, hi = self._qty_limits()
        if event.key == 'up' and lo + 1 < hi:
            lo += 1
        elif event.key == 'down' and lo > 1:
            lo -= 1
        elif event.key == 'shift+up' and hi <= len(self._raw_data):
            hi += 1
        elif event.key == 'shift+down' and lo + 1 < hi:
            hi -= 1
        else:
            return
        self.qty_slider.set_val([self._qty_pos[lo - 1], self._qty_pos[hi - 1]])

    def _apply(self, event):
        if not self._run_visible:
            return
        if self._plot_timer is not None:
            self._plot_timer.stop()
        self._plot_pending = False
        self._set_run_visible(False)
        self.update_plot(None)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def _live_plot_enabled(self):
        return self.btn_apply is None or not self._run_visible

    def _set_run_visible(self, visible):
        self._run_visible = bool(visible)
        if self.btn_apply is None:
            return
        self.btn_apply.label.set_visible(self._run_visible)
        self.btn_apply.ax.patch.set_visible(self._run_visible)
        for artist in self._stats_artists:
            artist.set_visible(not self._run_visible)

    def _redraw_axes(self, *axes):
        """Redraw slider axes without touching the main scatter plot."""
        canvas = getattr(self.fig, 'canvas', None)
        if canvas is None:
            return
        if not getattr(canvas, 'supports_blit', False):
            canvas.draw_idle()
            return
        try:
            renderer = canvas.get_renderer()
        except (AttributeError, RuntimeError, ValueError, TypeError):
            canvas.draw_idle()
            return
        if renderer is None:
            canvas.draw_idle()
            return
        try:
            for ax in axes:
                if ax is None:
                    continue
                ax.draw(renderer)
                canvas.blit(ax.bbox)
        except (AttributeError, RuntimeError, ValueError, TypeError):
            canvas.draw_idle()

    def _flush_plot_update(self):
        if not self._live_plot_enabled():
            return
        self._plot_busy = True
        try:
            self.update_plot(True)
            if self.fig is not None:
                self.fig.canvas.draw_idle()
        finally:
            self._plot_busy = False

    def _on_slider_idle(self, *args):
        if self._plot_busy:
            self._plot_pending = True
            return
        self._plot_pending = False
        self._flush_plot_update()
        if self._plot_pending:
            self._plot_pending = False
            if self._plot_timer is not None:
                self._plot_timer.start()

    def _on_slider_release(self, event):
        if self.fig is None or event.inaxes != self.axs[0, 1]:
            return
        if self._plot_timer is not None:
            self._plot_timer.stop()
        self._on_slider_idle()

    def _request_plot_update(self):
        """Coalesce slider-driven redraws so dragging stays interactive."""
        if not self._live_plot_enabled():
            return
        if self._plot_timer is None:
            self._flush_plot_update()
            return
        self._plot_timer.stop()
        self._plot_timer.start()

    def update_qty_slider(self, val):
        v1, v2 = self.qty_slider.val
        bottom, top = self.axs[0, 1].get_ylim()
        self.qty_slider.poly.set_xy([[0, bottom], [1, bottom],
                               [1, v1], [0, v1],
                               [0, v2], [1, v2],
                               [1, top], [0, top]])
        self._update_qty_text()
        if val is None:
            return
        self._redraw_axes(self.axs[0, 1])
        self._request_plot_update()

    def update_plot(self, val):
        # axis.cla()
        axmain = self.axs[0, 0]
        now = datetime.datetime.now()

        dis = np.inf
        dis_key = None

        range_ = self._qty_range()
        draw_key = (dis_key, range_, self._static_labels is not None)
        if draw_key == self._last_drawn and self.scat_ is not None:
            return

        if self._static_labels is None:
            cc, core_cc = self.dynamic_labeling_and_coloring(dis, range_)
        else:
            cc = self.clusters_pallete_
            core_cc = self.core_color

        if self._mst_pairs is not None:
            self._plot_edges(axmain, self.pos, cc, dis)  # edge_linewidth, edge_alpha, vary_line_width)

        if self.scat_ is None:
            self.scat_ = axmain.scatter(self.pos.T[0], self.pos.T[1], c=cc, s=self.node_size) # , alpha=self.node_alpha
            axmain.set_axis_off()

            if self.fig is not None and self._static_labels is None:
                self.annotation_ = axmain.annotate(
                    text='',
                    xy=(0, 0),
                    xytext=(10, 15),
                    textcoords='offset points',
                    bbox={'boxstyle': 'round'},
                    arrowprops={'arrowstyle': '->'}
                )
                self.annotation_.set_visible(False)
                # fig.canvas.mpl_connect('motion_notify_event', motion_hover)
                self.fig.canvas.mpl_connect('button_press_event', self.on_pick)

            if self.core_color is not None:
                # adding (red)dots at the node centers
                self.core_scat_ = axmain.scatter(self.pos.T[0], self.pos.T[1], c=core_cc, marker='.', s=self.node_size / 10)
        else:
            self.scat_.set_color(cc)
            if self.core_scat_ is not None and core_cc is not None:
                self.core_scat_.set_color(core_cc)

        self._last_drawn = draw_key

        td = datetime.datetime.now() - now
        if self._static_labels is None:
            if self._timer_text is None:
                self._timer_text = axmain.text(0.05, 0.95, f'{td.total_seconds():.3f}' + " sec",
                                               transform=self.fig.transFigure,
                                               # transform=plt.gcf().transFigure,
                                               verticalalignment='top', horizontalalignment='left')
            else:
                self._timer_text.set_text(f'{td.total_seconds():.3f}' + " sec")
            if self.qty_slider is not None:
                self._update_qty_text()
        if self.scat_ is not None and self.btn_apply is not None and not self._run_visible:
            if td.total_seconds() >= 3:
                self._set_run_visible(True)

    def plot(self, static_labels=None, axis=None, interactive=True,
             node_size=40, node_color=None,
             node_alpha=0.8, edge_alpha=0.15, edge_linewidth=8,
             core_color='purple',
             depth_formula=None,
             color_palette=None):
        """Plot the cluster tree with slider controls.

        Parameters
        ----------
        static_labels : array, optional
                If passed - no slider widgets

        axis : matplotlib axis, optional
                The axis to render the plot to

        node_size : int, optional (default 40)
                The size of nodes in the plot.

        node_color : matplotlib color spec, optional
                By default draws colors according to labels
                where alpha regulated by cluster size.

        node_alpha : float, optional (default 0.8)
                The alpha value (between 0 and 1) to render nodes with.

        edge_alpha : float, optional (default 0.4)
                The alpha value (between 0 and 1) to render nodes with.

        edge_linewidth : float, optional (default 2)
                The linewidth to use for rendering edges.

        core_color : matplotlib color spec, optional (default 'purple')
                Plots colors at the node centers.
                Can be omitted by passing None.

        Returns
        -------

        axis : matplotlib axis
                The axis used the render the plot.
        """
        try:
            logging.getLogger('matplotlib').setLevel(logging.WARNING)
            import matplotlib.pyplot as plt
            from matplotlib.widgets import Button
            from matplotlib.transforms import blended_transform_factory
            import matplotlib.colors as Colors
        except ImportError:
            raise ImportError('You must install the matplotlib library to plot cluster tree.')

        if color_palette is not None:
            try:
                import seaborn as sns
                color_palette = sns.color_palette(color_palette, 10+2)
            except ImportError:
                raise ImportError('You must install the seaborn library to use color palette codes.', color_palette)

        else:
            color_palette = _palette

        if self._raw_data.shape[0] > 32767:
            warn('Too many data points for safe rendering of a cluster tree!')
            return None

        self._static_labels = static_labels

        self.pos = self.decrease_dimensions()
        self.core_color = core_color
        if self.core_color is not None:
            self.core_color = Colors.to_rgba(self.core_color)
            self.core_colors_ = np.zeros(len(self._raw_data), (np.double, 4))
        self.node_size = node_size
        self.node_alpha = node_alpha

        self.fig = None
        self.axs = np.array([[None, None],[None,None]])
        self.btn_apply = None
        self._stats_text = None
        self._stats_artists = []
        self._run_visible = False

        self._last_drawn = None

        base_node_alpha = 0.8

        if axis is not None:
            axmain = axis
            self.axs[0, 0] = axis
        elif self._static_labels is not None:
            # fig = plt.figure()
            axmain = plt.gca()
            axmain.set_axis_off()
            self.axs[0, 0] = axmain
        else:
            self.fig, self.axs = plt.subplots(2, 2, width_ratios=[0.82, 0.18], height_ratios=[0.86, 0.14])
            axmain = self.axs[0, 0]

        self.outlier_color_ = axmain.get_facecolor()
        self.outlier_color_ = (1. - self.outlier_color_[0], 1. - self.outlier_color_[1], 1. - self.outlier_color_[2], 0.5)

        if self._static_labels is not None:
            self.convert_labels_to_colors(color_palette, base_node_alpha)
        else:
            if self.clusters_elder_ is None:
                self.clusters_elder_ = np.zeros(len(self._raw_data), int)
            if self.clusters_depth_ is None:
                self.clusters_depth_ = np.zeros(len(self._raw_data), int)
            if self.clusters_sum_edges_ is None:
                self.clusters_sum_edges_ = np.zeros(len(self._raw_data), np.double)
            if self.clusters_cumsum_edges_ is None:
                self.clusters_cumsum_edges_ = np.zeros(len(self._raw_data), np.double)
            if self.clusters_cumsum_heights_ is None:
                self.clusters_cumsum_heights_ = np.zeros(len(self._raw_data), int)

            slider_sizes_bg = self.bg_colors_and_pallete(color_palette, base_node_alpha)

        if axis is not None or self._static_labels is not None:
            self.update_plot(None)
            # plt.show()
            return axmain

        # dynamic with sliders
        # рисуем полотно и выводим слайдер количества
        # выводить статы по времени отрисовки
        #   если время превышает, то выводить кнопку Run и выводить только при её нажатии
        axvals = self.axs[1, 0]
        axqty = self.axs[0, 1]
        axbtn = self.axs[1, 1]
        num_points = len(self._raw_data)

        _num_edges = 2
        if self._has_values_arr:
            _num_edges = self._num_edges
        axvals.plot(self._values_arr[:_num_edges], scaley='log', color=self.outlier_color_)
        axvals.set_xticks([])
        axvals.tick_params(axis='y', labelsize=7)
        axvals.spines['top'].set_visible(False)
        axvals.spines['right'].set_visible(False)
        axvals.spines['bottom'].set_visible(False)

        n_pure = min(max(self._num_pure_edges, 0), max(_num_edges, 0))
        if n_pure > 0:
            axvals.axvspan(-0.5, n_pure - 0.5, facecolor=self.outlier_color_, alpha=0.06,
                           linewidth=0, edgecolor='none', zorder=0)
            trans = blended_transform_factory(axvals.transData, axvals.transAxes)
            total_edges = max(num_points - 1, 1)
            pct = 100. * n_pure / total_edges
            axvals.text((n_pure - 1) / 2., 0.5, 'Pure\n%d\n%.1f%%' % (n_pure, pct),
                        transform=trans,
                        horizontalalignment='center', verticalalignment='center',
                        fontsize=9, weight='ultralight', alpha=0.9, clip_on=True)
            if self._num_bulks is not None:
                axvals.text(n_pure - 0.5, 0.5, 'Bulks\n%d\n' % int(self._num_bulks),
                            transform=trans,
                            horizontalalignment='left', verticalalignment='center',
                            fontsize=9, weight='ultralight', alpha=0.9, clip_on=False)

        axbtn.set_axis_off()
        missing = num_points - self._num_edges - 1
        lines = []
        if missing <= 0:
            lines.append('Full')
        if self._mst_time is not None:
            lines.append('%.3f s' % float(self._mst_time))
        if missing > 0:
            _plural = 's' if missing > 1 else ''
            lines.append('missing %d edge%s' % (missing, _plural))
        self._stats_text = axbtn.text(0.0, 0.5, '\n'.join(lines),
                                      transform=axbtn.transAxes,
                                      horizontalalignment='left', verticalalignment='center',
                                      fontsize=9, weight='ultralight', alpha=0.9,
                                      linespacing=1.0)
        self._stats_artists = [self._stats_text]
        self.fig.subplots_adjust(wspace=0.04)

        self._set_qty_positions()
        pos = self._qty_pos
        axqty.plot(slider_sizes_bg[1:], pos[:-1], 'k_', scalex='log', color=self.outlier_color_)
        lo, hi = self._initial_qty_limits()
        self.qty_slider = _qty_range_slider(axqty, pos, valinit=(pos[lo - 1], pos[hi - 1]),
                                 color=(self.outlier_color_[0],self.outlier_color_[1],self.outlier_color_[2],0.2),
                                 track_color=(0.5, 0.5, 0.5, 0.05),
                                 handle_style={"": "_", "size": 30},
        )
        self._draw_qty_marks(axqty)

        self.btn_apply = Button(axbtn, 'Run', color='gray', hovercolor='green')
        self.btn_apply.on_clicked(self._apply)
        axbtn.set_axis_off()
        self._set_run_visible(False)

        self.qty_slider.on_changed(self.update_qty_slider)
        self.qty_slider.drawon = False

        self._plot_busy = False
        self._plot_pending = False
        self._plot_timer = None
        try:
            timer = self.fig.canvas.new_timer(interval=40)
            timer.single_shot = True
            timer.add_callback(self._on_slider_idle)
            self._plot_timer = timer
        except (AttributeError, RuntimeError, TypeError, ValueError):
            self._plot_timer = None

        cid = self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        self._key_cid = cid
        self._release_cid = self.fig.canvas.mpl_connect('button_release_event', self._on_slider_release)

        # init
        self.update_qty_slider(None)
        self.update_plot(None)

        plt.show()

        return axmain
