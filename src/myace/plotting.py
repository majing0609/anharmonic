# src/myace/plotting.py
import pandas as pd
import numpy as np
from typing import Union
from pathlib import Path

def _check_plotly():
    """Checks if plotly is installed and returns key functions."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        return go, make_subplots
    except ImportError:
        raise ImportError(
            "Plotting functionality requires plotly. "
            "Please install it using 'pip install myace[plotting]' or 'pip install plotly'."
        )

def calculate_fit_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates various error metrics from a pacemaker prediction DataFrame.

    Args:
        df (pd.DataFrame): DataFrame containing prediction results, typically
                           from a 'train_pred.pckl.gzip' file. It must contain
                           'energy_corrected_per_atom', 'energy_pred', 'forces',
                           and 'forces_pred' columns.

    Returns:
        pd.DataFrame: A new DataFrame with added metric columns.
    """
    df_out = df.copy()

    # Calculate energy metrics
    if 'energy_pred_per_atom' not in df_out.columns and 'energy_pred' in df_out.columns and 'NUMBER_OF_ATOMS' in df_out.columns:
        df_out['energy_pred_per_atom'] = df_out['energy_pred'] / df_out['NUMBER_OF_ATOMS']

    if 'energy_pred_per_atom' in df_out.columns and 'energy_corrected_per_atom' in df_out.columns:
        df_out['energy_error_per_atom'] = df_out['energy_pred_per_atom'] - df_out['energy_corrected_per_atom']

    # Calculate combined force metrics for both correlation and error plots
    def get_force_metrics(row):
        f_true, f_pred = row.get('forces'), row.get('forces_pred')
        if f_true is None or f_pred is None or f_true.size == 0:
            return np.nan, np.nan, np.nan
        
        assert isinstance(f_true, np.ndarray) and isinstance(f_pred, np.ndarray) and f_true.shape == f_pred.shape
        
        # For correlation plot (old method)
        dft_max_force_norm = np.max(np.linalg.norm(f_true, axis=1))
        ace_max_force_norm = np.max(np.linalg.norm(f_pred, axis=1))
        
        # For error plot (new method)
        force_error_rmse = np.sqrt(np.mean(np.linalg.norm(f_pred - f_true, axis=1)**2))
        
        return dft_max_force_norm, ace_max_force_norm, force_error_rmse

    force_metrics = df_out.apply(lambda row: pd.Series(get_force_metrics(row)), axis=1)
    force_metrics.columns = ['dft_max_force_norm', 'ace_max_force_norm', 'force_rmse']
    df_out = pd.concat([df_out, force_metrics], axis=1)

    # Calculate combined stress metrics for both correlation and error plots
    if 'stress' in df_out.columns and 'stress_pred' in df_out.columns:
        def get_stress_metrics(row):
            s_true, s_pred = row.get('stress'), row.get('stress_pred')
            if s_true is None or s_pred is None:
                return np.nan, np.nan, np.nan
            
            assert isinstance(s_true, np.ndarray) and isinstance(s_pred, np.ndarray) and s_true.shape == s_pred.shape

            stress_norm_true = np.linalg.norm(s_true)
            stress_norm_pred = np.linalg.norm(s_pred)
            stress_error_norm = np.linalg.norm(s_pred - s_true)
            
            return stress_norm_true, stress_norm_pred, stress_error_norm

        stress_metrics = df_out.apply(lambda row: pd.Series(get_stress_metrics(row)), axis=1)
        stress_metrics.columns = ['stress_norm_true', 'stress_norm_pred', 'stress_error_frobenius']
        df_out = pd.concat([df_out, stress_metrics], axis=1)

    return df_out


def plot_fit_analysis(df_metrics: pd.DataFrame, output_filename: Union[str, Path] = "fit_analysis.html"):
    """
    Generates a comprehensive 3x2 plot for analyzing fitting results,
    combining correlation plots (left column) and error analysis plots (right column).
    """
    go, make_subplots = _check_plotly()

    # --- Self-contained R2 score calculation for correlation plots ---
    def _calculate_r2_score(y_true, y_pred):
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1 - (ss_res / ss_tot) if ss_tot != 0 else 1.0 if ss_res == 0 else 0.0

    subplot_titles = [
        "Energy Correlation", "Energy Error Analysis",
        "Force Correlation", "Force Error Analysis",
        "Stress Correlation", "Stress Error Analysis"
    ]
    fig = make_subplots(rows=3, cols=2, subplot_titles=subplot_titles)

    # --- Row 1: Energy ---
    if 'energy_corrected_per_atom' in df_metrics and 'energy_pred_per_atom' in df_metrics:
        x_e_corr = df_metrics['energy_corrected_per_atom']
        y_e_corr = df_metrics['energy_pred_per_atom']
        fig.add_trace(go.Scatter(x=x_e_corr, y=y_e_corr, mode='markers', marker=dict(size=5, color='royalblue'),
                                 hovertext=[f"Name: {n}<br>Idx: {i}" for n, i in zip(df_metrics.get('name', ''), df_metrics.index)],
                                 hoverinfo='text'), row=1, col=1)
        # Error plot
        y_e_err = df_metrics['energy_error_per_atom'] * 1000
        fig.add_trace(go.Scatter(x=x_e_corr, y=y_e_err, mode='markers', marker=dict(size=5, color='crimson'),
                                 hovertext=[f"Name: {n}<br>Idx: {i}<br>E_Err: {err:.2f} meV/at" for n, i, err in zip(df_metrics.get('name', ''), df_metrics.index, y_e_err)],
                                 hoverinfo='text'), row=1, col=2)

    # --- Row 2: Forces ---
    if 'dft_max_force_norm' in df_metrics and 'ace_max_force_norm' in df_metrics:
        x_f_corr = df_metrics['dft_max_force_norm']
        y_f_corr = df_metrics['ace_max_force_norm']
        fig.add_trace(go.Scatter(x=x_f_corr, y=y_f_corr, mode='markers', marker=dict(size=5, color='royalblue'),
                                 hovertext=[f"Name: {n}<br>Idx: {i}" for n, i in zip(df_metrics.get('name', ''), df_metrics.index)],
                                 hoverinfo='text'), row=2, col=1)
        # Error plot
        y_f_err = df_metrics['force_rmse']
        fig.add_trace(go.Scatter(x=x_f_corr, y=y_f_err, mode='markers', marker=dict(size=5, color='crimson'),
                                 hovertext=[f"Name: {n}<br>Idx: {i}<br>F_RMSE: {err:.3f} eV/Å" for n, i, err in zip(df_metrics.get('name', ''), df_metrics.index, y_f_err)],
                                 hoverinfo='text'), row=2, col=2)

    # --- Row 3: Stress ---
    if 'stress_norm_true' in df_metrics and 'stress_norm_pred' in df_metrics:
        x_s_corr = df_metrics['stress_norm_true']
        y_s_corr = df_metrics['stress_norm_pred']
        fig.add_trace(go.Scatter(x=x_s_corr, y=y_s_corr, mode='markers', marker=dict(size=5, color='royalblue'),
                                 hovertext=[f"Name: {n}<br>Idx: {i}" for n, i in zip(df_metrics.get('name', ''), df_metrics.index)],
                                 hoverinfo='text'), row=3, col=1)
        # Error plot
        y_s_err = df_metrics['stress_error_frobenius']
        fig.add_trace(go.Scatter(x=x_s_corr, y=y_s_err, mode='markers', marker=dict(size=5, color='crimson'),
                                 hovertext=[f"Name: {n}<br>Idx: {i}<br>S_Err: {err:.3f} eV/Å³" for n, i, err in zip(df_metrics.get('name', ''), df_metrics.index, y_s_err)],
                                 hoverinfo='text'), row=3, col=2)

    # --- Update Axes and Add Helper Lines/Annotations ---
    plots_config = [
        {'x': x_e_corr, 'y': y_e_corr, 'row': 1, 'col': 1, 'x_title': "E_true (eV/at)", 'y_title': "E_pred (eV/at)"},
        {'x': x_f_corr, 'y': y_f_corr, 'row': 2, 'col': 1, 'x_title': "Max |F_true| (eV/Å)", 'y_title': "Max |F_pred| (eV/Å)"},
        {'x': x_s_corr, 'y': y_s_corr, 'row': 3, 'col': 1, 'x_title': "||S_true|| (eV/Å³)", 'y_title': "||S_pred|| (eV/Å³)"},
    ]
    for p in plots_config:
        # Update axes for correlation plots
        fig.update_xaxes(title_text=p['x_title'], row=p['row'], col=p['col'])
        fig.update_yaxes(title_text=p['y_title'], row=p['row'], col=p['col'])
        # Add diagonal line
        min_val, max_val = min(p['x'].min(), p['y'].min()), max(p['x'].max(), p['y'].max())
        fig.add_shape(type="line", x0=min_val, y0=min_val, x1=max_val, y1=max_val, line=dict(color="grey", width=1, dash="dash"), row=p['row'], col=p['col'])
        # Add R2 score
        valid = p['x'].notna() & p['y'].notna()
        if valid.sum() > 1:
            r2 = _calculate_r2_score(p['x'][valid], p['y'][valid])
            fig.add_annotation(text=f"<b>R²={r2:.4f}</b>", align='left', showarrow=False, xref='x domain', yref='y domain',
                               x=0.05, y=0.95, row=p['row'], col=p['col'], bordercolor="black", borderwidth=1)

    # Update axes for error plots
    fig.update_xaxes(title_text="E_true (eV/at)", row=1, col=2)
    fig.update_yaxes(title_text="E_error (meV/at)", row=1, col=2)
    fig.update_xaxes(title_text="Max |F_true| (eV/Å)", row=2, col=2)
    fig.update_yaxes(title_text="Force RMSE (eV/Å)", row=2, col=2)
    fig.update_xaxes(title_text="||S_true|| (eV/Å³)", row=3, col=2)
    fig.update_yaxes(title_text="Stress Error Norm (eV/Å³)", row=3, col=2)
    
    # Add horizontal y=0 lines for error plots
    for i in range(1, 4):
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=0, xref=f"x{i+3} domain", yref=f"y{i+3}",
                      line=dict(color="grey", width=1, dash="dash"))

    fig.update_layout(title_text="Comprehensive Model Fit Analysis", showlegend=False, width=1200, height=1400)
    fig.write_html(output_filename)
    print(f"Comprehensive analysis plot saved to {output_filename}")
