import numpy as np

# Grid World settings
rows, cols = 4, 4
goal = (3, 3)
pits = {(1, 1), (2, 1)}

gamma = 0.9
threshold = 0.0001

# Possible actions
actions = {
    "U": (-1, 0),
    "D": (1, 0),
    "L": (0, -1),
    "R": (0, 1)
}

# Initialize state values
V = np.zeros((rows, cols))

# Terminal states
terminal_states = pits | {goal}

# Value Iteration
while True:
    new_V = V.copy()

    for r in range(rows):
        for c in range(cols):

            state = (r, c)

            if state in terminal_states:
                new_V[r, c] = 0
                continue

            values = []

            for action, (dr, dc) in actions.items():
                nr = r + dr
                nc = c + dc

                # Stay in the same cell at boundaries
                if not (0 <= nr < rows and 0 <= nc < cols):
                    nr, nc = r, c

                next_state = (nr, nc)

                # Calculate reward
                if next_state == goal:
                    reward = 10
                elif next_state in pits:
                    reward = -10
                else:
                    reward = -1

                value = reward + gamma * V[nr, nc]
                values.append(value)

            new_V[r, c] = max(values)

    difference = np.max(np.abs(new_V - V))
    V = new_V

    if difference < threshold:
        break

# Display state values
print("STATE VALUES:")
print(np.round(V, 2))

# Find optimal policy
print("\nOPTIMAL POLICY:")

for r in range(rows):
    policy_row = []

    for c in range(cols):
        state = (r, c)

        if state == goal:
            policy_row.append("G")
        elif state in pits:
            policy_row.append("P")
        else:
            best_value = float("-inf")
            best_action = ""

            for action, (dr, dc) in actions.items():
                nr = r + dr
                nc = c + dc

                if not (0 <= nr < rows and 0 <= nc < cols):
                    nr, nc = r, c

                next_state = (nr, nc)

                if next_state == goal:
                    reward = 10
                elif next_state in pits:
                    reward = -10
                else:
                    reward = -1

                value = reward + gamma * V[nr, nc]

                if value > best_value:
                    best_value = value
                    best_action = action

            policy_row.append(best_action)

    print(policy_row)