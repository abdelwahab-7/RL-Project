import matplotlib
matplotlib.use('Agg') # Force non-GUI backend
import matplotlib.pyplot as plt
import io
import base64
import numpy as np
import torch
import seaborn as sns

def generate_dashboard(env_name, reward_hist, loss_hist, agent, params_hist=None, alpha_sensitivity=None):
    fig = plt.figure(figsize=(16, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    
    # Colors
    c_reward = '#2ecc71'
    c_loss = '#e74c3c'
    c_alpha = '#3498db'
    c_gamma = '#f39c12'
    c_eps = '#9b59b6'

    # ==========================================
    # 1. LEARNING CURVE (Top Left)
    # ==========================================
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_title("📈 Learning Performance", fontsize=12, fontweight='bold')
    ax1.plot(reward_hist, color=c_reward, alpha=0.4, label='Raw Score')
    
    if len(reward_hist) > 5:
        window = max(5, len(reward_hist)//10)
        trend = np.convolve(reward_hist, np.ones(window)/window, mode='valid')
        ax1.plot(range(len(reward_hist)-len(trend), len(reward_hist)), trend, color='#27ae60', linewidth=2, label='Trend')
    
    ax1.set_ylabel("Score"); ax1.set_xlabel("Episode"); ax1.legend(loc='upper left'); ax1.grid(True, alpha=0.2)

    # ==========================================
    # 2. ALPHA IMPACT (Top Right)
    # ==========================================
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_title("⚡ Tuning Impact (Alpha vs Score)", fontsize=12, fontweight='bold')
    
    if alpha_sensitivity and len(alpha_sensitivity) > 0:
        alphas, scores = zip(*alpha_sensitivity)
        if len(alphas) > 1:
            ax2.plot(alphas, scores, color='#2c3e50', alpha=0.3, linestyle='--', zorder=1)
        
        sc = ax2.scatter(alphas, scores, c=range(len(scores)), cmap='viridis', s=60, edgecolors='k', zorder=2)
        cbar = plt.colorbar(sc, ax=ax2)
        cbar.set_label('Time (Newer is Brighter)')
        
        min_a, max_a = min(alphas), max(alphas)
        if min_a == max_a: ax2.set_xlim(max(0, min_a - 0.2), min_a + 0.2)
        
        ax2.set_xlabel("Alpha (Learning Rate)"); ax2.set_ylabel("Avg Reward"); ax2.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, "Collecting Data...", ha='center', color='#777')

    # ==========================================
    # 3. HYPERPARAMETER TRACE (Bottom Left)
    # ==========================================
    ax3 = fig.add_subplot(gs[1, 0])
    
    if hasattr(agent, 'policy_QN') and len(loss_hist) > 5:
        ax3.set_title("🔥 DQN Training Loss", fontsize=12, fontweight='bold')
        ax3.plot(loss_hist, color=c_loss, linewidth=1)
        ax3.set_yscale('log'); ax3.set_ylabel("Loss"); ax3.set_xlabel("Steps")
    
    elif params_hist and len(params_hist.get('alpha', [])) > 1:
        ax3.set_title("🎛️ Parameter Tuning History", fontsize=12, fontweight='bold')
        ax3_r = ax3.twinx()
        
        l1, = ax3.plot(params_hist['alpha'], color=c_alpha, label='Alpha', linestyle='--')
        l2, = ax3.plot(params_hist['gamma'], color=c_gamma, label='Gamma', linestyle='-.')
        l3, = ax3_r.plot(params_hist['epsilon'], color=c_eps, label='Epsilon', linewidth=2)
        
        ax3.set_ylabel("Alpha / Gamma")
        ax3_r.set_ylabel("Epsilon", color=c_eps)
        lines = [l1, l2, l3]
        ax3.legend(lines, [l.get_label() for l in lines], loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3)
    else:
        ax3.text(0.5, 0.5, "Waiting for Params...", ha='center')
    ax3.grid(True, alpha=0.2)

    # ==========================================
    # 4. POLICY / VALUE HEATMAP (Bottom Right)
    # ==========================================
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_title(f"🗺️ {env_name.capitalize()} Policy Map", fontsize=12, fontweight='bold')

    try:
        q_source = getattr(agent, 'Q', getattr(agent, 'q', None))

        # --- FROZEN LAKE ---
        if env_name == 'frozenlake':
            grid_size = 4
            q_matrix = np.zeros((grid_size, grid_size))
            policy_text = {}
            arrow_map = {0: '←', 1: '↓', 2: '→', 3: '↑'}
            
            if hasattr(agent, 'policy_QN'): 
                agent.policy_QN.eval()
                with torch.no_grad():
                    all_states = torch.tensor([[ (i%4)/3.0, (i//4)/3.0 ] for i in range(16)], dtype=torch.float).to(agent.device)
                    q_vals = agent.policy_QN(all_states)
                    for i in range(16):
                        r, c = i // 4, i % 4
                        q_matrix[r, c] = q_vals[i].max().item()
                        policy_text[(r, c)] = arrow_map[q_vals[i].argmax().item()]
            elif q_source is not None:
                is_array = isinstance(q_source, (np.ndarray, list))
                for s_idx in range(16):
                    r, c = s_idx // 4, s_idx % 4
                    qs = None
                    if is_array:
                        if s_idx < len(q_source): qs = q_source[s_idx]
                    elif s_idx in q_source: qs = q_source[s_idx]
                    if qs is not None:
                        q_matrix[r, c] = np.max(qs)
                        policy_text[(r, c)] = arrow_map[np.argmax(qs)]
            
            sns.heatmap(q_matrix, ax=ax4, cmap="Blues", annot=False, cbar=True)
            
            # Dynamic Contrast Arrows
            q_min, q_max = np.min(q_matrix), np.max(q_matrix)
            rng = q_max - q_min if (q_max - q_min) > 0 else 1.0
            for (r, c), arrow in policy_text.items():
                text_color = 'white' if ((q_matrix[r, c] - q_min) / rng) > 0.5 else '#333'
                ax4.text(c+0.5, r+0.5, arrow, ha='center', va='center', fontsize=20, fontweight='bold', color=text_color)

        # --- MOUNTAIN CAR (FIXED) ---
        elif env_name == 'mountaincar':
            res = 25 
            pos = np.linspace(-1.2, 0.6, res)
            vel = np.linspace(-0.07, 0.07, res)
            v_grid = np.zeros((res, res))
            
            if hasattr(agent, 'policy_QN'): 
                agent.policy_QN.eval()
                with torch.no_grad():
                    for i, v in enumerate(vel):
                        for j, p in enumerate(pos):
                            t = torch.tensor([p, v], dtype=torch.float).to(agent.device).unsqueeze(0)
                            v_grid[i, j] = agent.policy_QN(t).max().item()
            else: 
                POS_BINS = np.linspace(-1.2, 0.6, 20)
                VEL_BINS = np.linspace(-0.07, 0.07, 20)
                is_array = isinstance(q_source, (np.ndarray, list))
                
                for i, v in enumerate(vel):
                    for j, p in enumerate(pos):
                        p_idx = np.digitize(p, POS_BINS); v_idx = np.digitize(v, VEL_BINS)
                        flat_idx = p_idx + (v_idx * 21)
                        val = -200.0 # Default background
                        if is_array:
                            if flat_idx < len(q_source): val = np.max(q_source[flat_idx])
                        elif q_source and flat_idx in q_source:
                            val = np.max(q_source[flat_idx])
                        v_grid[i, j] = val

            v_grid = np.flipud(v_grid)
            
            # --- CRITICAL FIX: Removed vmin/vmax to allow auto-scaling ---
            im = ax4.imshow(v_grid, cmap="magma", aspect='auto', interpolation='bicubic') 
            plt.colorbar(im, ax=ax4)
            ax4.set_xlabel("Position"); ax4.set_ylabel("Velocity"); ax4.set_xticks([]); ax4.set_yticks([])

        # --- CARTPOLE ---
        elif env_name == 'cartpole':
             res = 25
             angs = np.linspace(-0.2, 0.2, res); ang_vs = np.linspace(-2.0, 2.0, res)
             v_grid = np.zeros((res, res))
             for i, av in enumerate(ang_vs):
                 for j, a in enumerate(angs):
                     if hasattr(agent, 'policy_QN'):
                         with torch.no_grad():
                             t = torch.tensor([0,0,a,av], dtype=torch.float).to(agent.device).unsqueeze(0)
                             v_grid[i,j] = agent.policy_QN(t).max().item()
                     else:
                         v_grid[i,j] = 0 
             v_grid = np.flipud(v_grid)
             sns.heatmap(v_grid, ax=ax4, cmap="coolwarm", cbar=True)
             ax4.set_xlabel("Pole Angle"); ax4.set_ylabel("Angular Velocity")

        # --- BREAKOUT ---
        elif env_name == 'breakout':
             res = 20
             bx_vals = np.linspace(0, 1.0, res); by_vals = np.linspace(0, 1.0, res)
             v_grid = np.zeros((res, res))
             FIXED_PADDLE = 0.5; FIXED_VX = 0.02; FIXED_VY = 0.03
             POS_BINS = np.linspace(0, 1.0, 6)
             
             for i, by in enumerate(by_vals):
                 for j, bx in enumerate(bx_vals):
                     if hasattr(agent, 'policy_QN'): 
                         state = torch.tensor([bx, by, FIXED_VX, FIXED_VY, FIXED_PADDLE], dtype=torch.float).to(agent.device)
                         with torch.no_grad():
                             v_grid[i,j] = agent.policy_QN(state.unsqueeze(0)).max().item()
                             
                     elif q_source is not None:
                         d_bx = np.digitize(bx, POS_BINS); d_by = np.digitize(by, POS_BINS)
                         d_px = np.digitize(FIXED_PADDLE, POS_BINS); d_vx = 1; d_vy = 1
                         idx = d_bx + (d_by*7) + (d_px*49) + (d_vx*343) + (d_vy*686)
                         val = -100.0
                         if isinstance(q_source, (np.ndarray, list)):
                             if idx < len(q_source): val = np.max(q_source[idx])
                         elif idx in q_source:
                             val = np.max(q_source[idx])
                         v_grid[i,j] = val

             v_grid = np.flipud(v_grid) 
             sns.heatmap(v_grid, ax=ax4, cmap="inferno", cbar=True, xticklabels=False, yticklabels=False)
             ax4.set_xlabel("Ball X Position"); ax4.set_ylabel("Ball Y Height")
             
    except Exception as e:
        ax4.text(0.5, 0.5, f"Viz Error:\n{str(e)}", ha='center', color='red', fontsize=8)

    # Export
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=90)
    buf.seek(0)
    img_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close(fig)
    return img_b64
