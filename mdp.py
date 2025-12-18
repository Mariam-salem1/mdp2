import streamlit as st
import numpy as np
import random
import time
import pandas as pd # Make sure to install pandas: pip install pandas

# --- 1. CONFIGURATION & CONSTANTS ---
FLOORS = [1, 2, 3]
ACTIONS = ["UP", "DOWN", "STAY", "PICK"]
ACTION_UP = 0
ACTION_DOWN = 1
ACTION_STAY = 2
ACTION_PICK = 3

# Hyperparameters
ALPHA = 0.1   
GAMMA = 0.9   
EPSILON = 0.1 

# --- 2. ENVIRONMENT CLASS ---
class ElevatorEnv:
    def __init__(self):
        self.reset()

    def reset(self):
        self.elevator_floor = 1
        self.request_mask = 0
        return self._get_state()

    def _get_state(self):
        return (self.elevator_floor, self.request_mask)

    def step(self, action):
        reward = 0
        done = False 
        
        # Execute Action
        if action == ACTION_UP:
            if self.elevator_floor < 3:
                self.elevator_floor += 1
                reward -= 0.5 
            else:
                reward -= 10 
        
        elif action == ACTION_DOWN:
            if self.elevator_floor > 1:
                self.elevator_floor -= 1
                reward -= 0.5 
            else:
                reward -= 10 
        
        elif action == ACTION_STAY:
            reward -= 0.5 
        
        elif action == ACTION_PICK:
            floor_idx = self.elevator_floor - 1 
            if (self.request_mask >> floor_idx) & 1:
                reward += 5 # High reward for picking
                self.request_mask &= ~(1 << floor_idx)
            else:
                reward -= 2 

        # Penalty for pending requests
        pending_count = bin(self.request_mask).count('1')
        reward -= 1 * pending_count

        # New Requests Arrival
        for f in FLOORS:
            if random.random() < 0.1:
                f_idx = f - 1
                self.request_mask |= (1 << f_idx)

        return self._get_state(), reward, done

# --- 3. AGENT ---
class QLearningAgent:
    def __init__(self):
        self.q_table = {}

    def get_q_values(self, state):
        if state not in self.q_table:
            self.q_table[state] = np.zeros(len(ACTIONS))
        return self.q_table[state]

    def choose_action(self, state, epsilon=EPSILON):
        if random.random() < epsilon:
            return random.randint(0, len(ACTIONS) - 1)
        else:
            return np.argmax(self.get_q_values(state))

    def update(self, state, action, reward, next_state):
        q_current = self.get_q_values(state)[action]
        q_next_max = np.max(self.get_q_values(next_state))
        new_q = q_current + ALPHA * (reward + GAMMA * q_next_max - q_current)
        self.q_table[state][action] = new_q

# --- 4. STREAMLIT GUI ---
st.set_page_config(page_title="Smart Elevator RL", page_icon="🏢", layout="wide")

# Custom CSS for better UI
st.markdown("""
<style>
    .floor-container {
        border: 2px solid #444;
        border-radius: 10px;
        padding: 10px;
        margin-bottom: 5px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        font-family: monospace;
        font-size: 18px;
        transition: all 0.3s ease;
    }
    .elevator-active {
        background-color: #FDD835; /* Gold/Yellow */
        color: black;
        box-shadow: 0 0 10px #FDD835;
        border: 2px solid #FFF;
    }
    .elevator-inactive {
        background-color: #262730;
        color: #888;
    }
    .passenger-waiting {
        color: #FF5252;
        font-weight: bold;
        animation: blink 1s infinite;
    }
    .passenger-none {
        color: #333;
    }
    @keyframes blink {
      50% { opacity: 0.5; }
    }
</style>
""", unsafe_allow_html=True)

st.title("🏢 Intelligent Elevator System (RL)")
st.markdown("### Reinforcement Learning Project | Q-Learning")

# Session State
if 'agent' not in st.session_state:
    st.session_state.agent = QLearningAgent()
if 'trained' not in st.session_state:
    st.session_state.trained = False
if 'training_history' not in st.session_state:
    st.session_state.training_history = []

# --- SIDEBAR ---
with st.sidebar:
    st.header("⚙️ Control Panel")
    episodes = st.slider("Training Episodes", 500, 5000, 2000)
    
    if st.button("🚀 Train New Agent", use_container_width=True):
        env = ElevatorEnv()
        agent = QLearningAgent() # Reset agent
        rewards_history = []
        
        status = st.info("Training in progress...")
        progress_bar = st.progress(0)
        
        for i in range(episodes):
            state = env.reset()
            total_r = 0
            for _ in range(50):
                action = agent.choose_action(state)
                next_state, reward, _ = env.step(action)
                agent.update(state, action, reward, next_state)
                state = next_state
                total_r += reward
            rewards_history.append(total_r)
            
            if i % (episodes // 100) == 0:
                progress_bar.progress(i / episodes)
        
        progress_bar.progress(1.0)
        status.success("Training Complete!")
        
        st.session_state.agent = agent
        st.session_state.trained = True
        st.session_state.training_history = rewards_history

    if st.session_state.trained:
        st.write("---")
        st.markdown("**Training Performance:**")
        # Moving average for smoother chart
        data = pd.DataFrame(st.session_state.training_history, columns=["Reward"])
        data["Smooth"] = data["Reward"].rolling(window=50).mean()
        st.line_chart(data["Smooth"], height=200)

# --- MAIN SIMULATION AREA ---
col1, col2 = st.columns([1, 1.5])

with col1:
    st.subheader("🏢 Building View")
    sim_placeholder = st.empty()

with col2:
    st.subheader("📊 Live Stats")
    stats_placeholder = st.empty()

# RUN SIMULATION BUTTON
if st.button("▶️ Start Live Simulation", type="primary", use_container_width=True):
    if not st.session_state.trained:
        st.error("⚠️ Please train the agent first!")
    else:
        env = ElevatorEnv()
        agent = st.session_state.agent
        state = env.reset()
        total_reward = 0
        
        # Run 20 Steps Simulation
        for step in range(25):
            action_idx = agent.choose_action(state, epsilon=0) # Exploit only
            
            # Update Environment
            next_state, reward, _ = env.step(action_idx)
            total_reward += reward
            
            e_floor, mask = state
            
            # -- RENDER GUI --
            
            # 1. Building Render (HTML/CSS)
            building_html = ""
            for f in [3, 2, 1]:
                is_elevator = (f == e_floor)
                has_request = (mask >> (f-1)) & 1
                
                # Classes
                elev_class = "elevator-active" if is_elevator else "elevator-inactive"
                pass_class = "passenger-waiting" if has_request else "passenger-none"
                pass_icon = "🚶 WAIT" if has_request else ""
                elev_icon = "🛗" if is_elevator else ""
                
                building_html += f"""
                <div class="floor-container {elev_class}">
                    <span>Floor {f}</span>
                    <span style="font-size:30px;">{elev_icon}</span>
                    <span class="{pass_class}">{pass_icon}</span>
                </div>
                """
            sim_placeholder.markdown(building_html, unsafe_allow_html=True)
            
            # 2. Stats Render
            with stats_placeholder.container():
                c1, c2 = st.columns(2)
                c1.metric("Step", f"{step+1}/25")
                c2.metric("Total Reward", f"{total_reward:.1f}")
                
                c3, c4 = st.columns(2)
                c3.metric("Action", ACTIONS[action_idx])
                
                # Pending Requests logic
                pending = bin(mask).count('1')
                c4.metric("Pending Requests", f"{pending}", delta_color="inverse")

            state = next_state
            time.sleep(0.7) # Animation Delay
            
        st.success(f"Simulation Finished! Final Score: {total_reward}")