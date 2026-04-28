import random
import numpy as np
from tqdm import trange
from typing import Callable, List, Any
from functools import namedtuple
import torch
import torch.nn as nn
import torch.optim as optim

State = namedtuple("State", ["board", "action_masks", "legal_actions", "player_id", "done"])
Transition = namedtuple("Transition", ["states", "actions", "next_states", "rewards", "dones"])


"""
(Online RL, Agent design)
======================================================================================
Problem: design an agent to play the SuperTicTacToeEnv game against the random agent, rule agent and yourself.
Game rule: you are player-0, the other agent is player-1

You can either use [training based] or [LLM based] to design the agent.
If  ask for a job on RL, you can only choose [training based] (described in requirements).

Requirements:
    1. Modify the MyAgent to create your own policy.
    2. [training based] If needed, use the ReplayBuffer to store the transitions, you can also design your own buffer.
    3. [LLM based] You may need the 'render' information (string representation of the board) to generate the action.
    4. An acceptable winning rate against the random should be > 80%.
    5. You can use any deep learning framework you want (torch, tensorflow, jax, etc.)
    6. If [training based], you need to write the PPO algorithm from scratch (cannot copy from other codes).
======================================================================================
"""


class SuperTicTacToeEnv(object):
    """
    The game board is of size 6x6.
    The first player who get 4 in a row/column/across the diagonal is the winner.
    The state is of shape (6, 6, 2), with 0-channel: board for player-0 and 1-channel: board for player-1.
    The action is an integer between 0 and 35.
    """

    def __init__(self, random_place_prob=0.0):
        self.winner = -1
        self.player_id = 0  # current player id
        self.board = np.zeros((6, 6, 2))
        self.is_game_over = False

        self.random_place_prob = random_place_prob
        self.perturbations = [(-1, -1), (-1, 1), (1, -1), (1, 1), (0, -1), (0, 1), (-1, 0), (1, 0)]

    def reset(self, rand_start=False):
        """ """
        self.winner = -1
        self.player_id = random.randint(0, 1) if rand_start else 0
        self.board = np.zeros((6, 6, 2))
        self.is_game_over = False
        return self.get_state()

    def step(self, action):
        row, col = int(action // 6), int(action % 6)
        occupied = self.board.sum(axis=-1).reshape(-1)
        assert occupied[action] == 0, f"The position ({row}, {col}) is occupied !"

        if np.random.random() > self.random_place_prob:
            self.board[row, col, self.player_id] += 1  # selection accepted
        else:
            dr, dc = self.perturbations[np.random.choice(range(8))]
            row += dr
            col += dc
            if 0 <= row <= 5 and 0 <= col <= 5:  # inside the board
                action_id = row * 6 + col
                if occupied[action_id] == 0:  # not occupied
                    self.board[row, col, self.player_id] += 1

        rewards = [0, 0]

        if self.check_winner():
            self.winner = self.player_id
            self.is_game_over = True
            rewards[self.winner] = 1
            rewards[1 - self.winner] = 0
            # winner -> 1, loser -> -1, tie -> 0

        if self.board.sum(axis=-1).all():  # no place to take actions
            self.is_game_over = True

        self.player_id = 1 - self.player_id
        return self.get_state(), rewards

    def get_legal_actions(self) -> list:
        vec_board = self.board.reshape(-1, 2)
        return [i_ for i_ in range(36) if not any(vec_board[i_, :])]

    def get_state(self) -> State:
        """
        :return: board, legal_actions(1=legal, 0=occupied), player_id, done
        """
        assert self.board.max() <= 1
        return State(
            board=self.board,
            action_masks=1 - self.board.sum(axis=-1).reshape(-1),
            legal_actions=self.get_legal_actions(),
            player_id=self.player_id,
            done=self.is_game_over,
        )

    def check_winner(self) -> bool:
        """
        check whether the current player is the winner
        """
        board = self.board[:, :, self.player_id]

        for i in range(6):  # i-th row
            # row or column
            if any(sum(board[i, j : j + 4]) >= 4 for j in range(3)) or any(
                sum(board[j : j + 4, i]) >= 4 for j in range(3)
            ):
                return True
            # diagonally
            if i < 3:
                if any(sum(board[i + j, k + j] for j in range(4)) >= 4 for k in range(3)):  # done-side
                    return True

                if any(sum(board[i + j, 5 - j - k] for j in range(4)) >= 4 for k in range(3)):  # up-side
                    return True
        return False

    @staticmethod
    def get_winner_pattern():
        patterns = []
        for i in range(6):  # i-th row
            # row or column
            for j in range(3):
                board = np.zeros((6, 6))
                board[i, j : j + 4] = 1
                patterns.append(board)

                board = np.zeros((6, 6))
                board[j : j + 4, i] = 1
                patterns.append(board)

        for i in range(3):
            for k in range(3):
                board_done = np.zeros((6, 6))
                board_up = np.zeros((6, 6))
                for j in range(4):
                    board_done[i + j, k + j] = 1
                    board_up[i + j, 5 - j - k] = 1
                patterns.append(board_done)
                patterns.append(board_up)
        return patterns

    def play_agent(self, agent):
        if hasattr(agent, "training"):
            agent.training = False

        state = self.reset()
        print("Human player id = 0 ('O'), AI player id = 1  ('X')")
        print("New game:")
        self.render(show_act_idx=True)
        while not state.done:
            if state.player_id == 0:  # human player
                action = input("Please enter your action index:")
                if action == "q":
                    print("Quit the game!")
                    return
                try:
                    action = int(action)
                    while state.action_masks[action] == 0:
                        print(f"Position {action} is occupied!")
                        action = int(input(f"Please enter your action index: (position {action} is occupied!)"))
                except ValueError:
                    print(f"Invalid action={action}!")
                    continue
            else:
                action = agent.sample_actions(state)
            state, _ = self.step(action)
            print(f"Player{1-state.player_id} choose action={action}:")
            self.render(show_act_idx=True)

        if self.winner > -1:
            print(f"Player {self.winner} wins!")

    def render(self, board=None, mark: int = 0, show_act_idx: bool = False):
        if board is None:
            board = self.board

        if board.ndim < 3:
            board = np.concatenate([board[:, :, np.newaxis], np.zeros((6, 6, 1))], axis=-1)
            if mark != 0:
                board = board[:, :, [1, 0]]

        board_str = ""
        for row in range(6):
            board_str += "|"
            for col in range(6):
                if board[row, col, 0] > 0:
                    board_str += "  O "
                elif board[row, col, 1] > 0:
                    board_str += "  X "
                elif show_act_idx:
                    board_str += f"[{row*6+col}]".rjust(4)
                else:
                    board_str += "  _ "
            board_str += "|\n"

        print(board_str)
        return board_str

    def self_check(self, num_check_runs: int = 10000):

        # before check: set the environment to be deterministic
        __random_place_prob = self.random_place_prob
        __winner_patters = self.get_winner_pattern()
        self.random_place_prob = 0

        for _ in trange(num_check_runs):
            board, _, _, done = self.reset()
            while not done:
                a = np.random.choice(self.get_legal_actions())
                (board, _, _, done), _ = self.step(a)

            if self.winner == -1:
                assert not self.get_legal_actions(), "No legal actions should be available"
            else:
                assert any((board[:, :, self.winner] * __winner_patters).sum(axis=-1).sum(axis=-1) >= 4), "winner error"

        print("check passed!")
        self.random_place_prob = __random_place_prob

    def eval_agents(self, player_0, player_1, num_episodes: int = 1000):
        wins, lengths = [], []
        agents = {0: player_0, 1: player_1}
        for _ in range(num_episodes):
            state = self.reset()
            episode_len = 0
            while not state.done:
                action = agents[state.player_id].sample_actions(state)
                state, _ = self.step(action)
                episode_len += 1
            # episodic statistics from wrappers/EpisodeMonitor
            wins.append(self.winner)
            lengths.append(episode_len)

        lengths = np.array(lengths)
        return wins, lengths


if __name__ == "__main__":

    """
    Question 1: Read the code and clarify what's the state space, action space, reward in the SuperTicTacToeEnv class.
    Example: action space: integer in [0, 1, 2, ..., 35]

    state space: board, legal_actions(1=legal, 0=occupied), player_id, done
    action space: integer in [0, 1, 2, ..., 35]
    reward: winner -> 1, loser -> -1, tie -> 0
    """

    """
    Question 2: Modify the RandomAgent (which we call RuleAgent here) so that it can play slightly better against the RandomAgent using some
    rull (e.g. try to take a move around its former move.)
    Try to be simple, show the competition results between RuleAgent and RandomAgent (1000 games).
    """

    class RandomAgent:
        name = "random_agent"

        def sample_actions(self, state: State):
            return np.random.choice(state.legal_actions)

    class RuleAgent:
        name = "rule_agent"

        def sample_actions(self, state: State) -> int:
            borad = state.board
            legal_actions = list(state.legal_actions)
            player_id = state.player_id

            occupied = []
            for i in range(6):
                for j in range(6):
                    if borad[i, j, player_id] == 1:
                        occupied.append((i, j))

            action_list = []
            perturbations = [(-1, -1), (-1, 1), (1, -1), (1, 1), (0, -1), (0, 1), (-1, 0), (1, 0)]
            for i, j in occupied:
                for nx, ny in perturbations:
                    dx, dy = i + nx, j + ny
                    if 0 <= dx < 6 and 0 <= dy < 6:
                        action = dx * 6 + dy
                        if action in legal_actions and action not in action_list:
                            action_list.append(action)

            if action_list:
                return np.random.choice(action_list)
            
            return np.random.choice(state.legal_actions)

            

    """
    Question 3: Write a PPO algorithm from scratch (cannot copy from other codes) and train it from scratch.
    Please answer the following questions concisely (in one or two sentences),and then complete the code and show the results.
    
    Q 3.1. Is PPO on-policy or off-policy? Do you need to use a replay buffer?
    PPO is on-policy. No need.
    
    Q 3.2. What is the advantage function in PPO? How will you estimate it in this problem?

    A(s,a) = Q(s,a) - V(s) , using returns from rewards to estimate.
    
    Q 3.3. Implement the PPO algorithm from scratch.
    
    """

    """
    Below are helper functions for running the game. You may choose to use them or not.
    """

    class ReplayBuffer:
        def __init__(
            self,
            capacity: int = 100000,
            obs_shape=(6, 6, 2),
        ):
            self.capacity = capacity
            self.observations = np.empty((capacity, *obs_shape), dtype=np.float32)
            self.actions = np.empty((capacity,), dtype=np.int32)
            self.rewards = np.empty((capacity,), dtype=np.float32)
            self.dones = np.empty((capacity,), dtype=np.float32)  # = 1 - done

            self.size = 0
            self.insert_index = 0

        def add(self, state: State, action: int, reward: float, done: bool):

            obs = state.board[:, :, [state.player_id, 1 - state.player_id]]
            self.observations[self.insert_index] = obs
            self.actions[self.insert_index] = action
            self.rewards[self.insert_index] = reward
            self.dones[self.insert_index] = 1 - done

            # update the indices
            self.insert_index = (self.insert_index + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

        def sample(self, batch_size: int):
            indices = np.random.randint(0, self.size, size=batch_size)
            return Transition(
                states=self.observations[indices],
                actions=self.actions[indices],
                next_states=self.observations[indices + 1],
                rewards=self.rewards[indices],
                dones=self.dones[indices],
            )

        def __len__(self):
            return self.size

    class MyAgent:
        name = "my_agent"

        def __init__(
            self,
        ):
            self.net = nn.Sequential(
                nn.Flatten(),
                nn.Linear(6 * 6 * 2, 128),
                nn.ReLU(),
            )

            self.policy_head = nn.Linear(128, 36)
            self.value_head = nn.Linear(128, 1)

            self.optimizer = optim.Adam(
                list(self.net.parameters()) +
                list(self.policy_head.parameters()) +
                list(self.value_head.parameters()),
                lr = 1e-3
            )

            self.gamma = 0.99
            self.eps_clip = 0.1

        def sample_actions(self, state: State):
            obs = torch.tensor(state.board, dtype= torch.float32).unsqueeze(0)
            feat = self.net(obs)
            logits = self.policy_head(feat)

            # mask for legal action
            mask = np.zeros(36)
            for a in state.legal_actions:
                mask[a] = 1
            
            mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

            logits = logits - (1 - mask) * 1e8
            
            probs = torch.softmax(logits, dim=1)
            dist = torch.distributions.Categorical(probs)

            action = dist.sample().item()

            return action

        def train(self, batch: Transition):
            states = torch.tensor(batch.states, dtype=torch.float32)
            actions = torch.tensor(batch.actions)
            rewards = torch.tensor(batch.rewards, dtype=torch.float32)
            dones = torch.tensor(batch.dones, dtype=torch.float32)

            # forward
            feat = self.net(states)
            logits = self.policy_head(feat)
            values = self.value_head(feat).squeeze()

            dist = torch.distributions.Categorical(logits=logits)
            log_probs = dist.log_prob(actions)

            # return
            returns = []
            G = 0
            for r, d in zip(reversed(rewards), reversed(dones)):
                G = r + self.gamma * G * (1 - d)
                returns.insert(0,G)
            returns = torch.tensor(returns, dtype=torch.float32)


            adv =returns - values.detach()

            ratios = torch.exp(log_probs - log_probs.detach())
            surr1 = ratios * adv
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1+ self.eps_clip) * adv

            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = (returns - values).pow(2).mean()

            loss = policy_loss + 0.5 * value_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

    """
        The simplest code for running the game:
    """

    env = SuperTicTacToeEnv()
    agent = RandomAgent()
    winners = []
    for t_ in trange(1000):
        state = env.reset()
        while not state.done:
            a = agent.sample_actions(state)
            state, rewards = env.step(a)
        winners.append(env.winner)
    print(f"Player-0 winning rate: {np.mean(winners) * 100:.2f}%")
    print("Final board: (without action indices)")
    env.render(show_act_idx=False)
    print("Final board: (with action indices)")
    env.render(show_act_idx=True)

    """
    Or you can compare two agents in object format:
    """
    wins, lengths = env.eval_agents(player_0=RuleAgent(), player_1=RandomAgent(), num_episodes=1000)
    print(f"Player-0 winning rate: {wins.count(0) / len(wins) * 100:.2f}%")
    print(f"Player-1 winning rate: {wins.count(1) / len(wins) * 100:.2f}%")
    print(f"Tie rate: {wins.count(-1) / len(wins) * 100:.2f}%")
    print(f"Average episode length: {np.mean(lengths):.2f}")

    """
    You can be the player-0 and play against another agent:
    """
    # env.play_agent(agent=RandomAgent())

    # evaluation
    wins, lengths = env.eval_agents(player_0=MyAgent(), player_1=RandomAgent(), num_episodes=5000)
    print(f"Player-0 winning rate: {wins.count(0) / len(wins) * 100:.2f}%")
    print(f"Player-1 winning rate: {wins.count(1) / len(wins) * 100:.2f}%")
    print(f"Tie rate: {wins.count(-1) / len(wins) * 100:.2f}%")
    print(f"Average episode length: {np.mean(lengths):.2f}")
