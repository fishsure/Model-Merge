from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=2)
def webshop_engine(data_root, index_root, mode):
    from recipe.webshop.env.engine import WebShopEngine

    if mode == "full":
        from recipe.webshop.env.full_data import load_full_product_index

        index = load_full_product_index(index_dir=index_root, search_top_k=50)
        return WebShopEngine(index, search_top_k=50)

    from recipe.webshop.env.data import load_product_index

    return WebShopEngine(load_product_index(data_dir=data_root, index_dir=index_root))


@lru_cache(maxsize=1)
def install_alfworld_cleanup():
    """Reuse one private planner per worker across serialized episodes."""
    import fast_downward
    from textworld.envs.pddl.pddl import PddlEnv

    # Loading a deleted copy per episode consumes disk until the worker exits,
    # even after dlclose. Reset the state and reuse the worker-local handle.
    fast_downward.load_lib = lru_cache(maxsize=1)(fast_downward.load_lib)
    original_close = PddlEnv.close

    def close(env):
        library = getattr(env, "downward_lib", None)
        try:
            original_close(env)
        finally:
            if library is not None:
                env.downward_lib = None
                library.cleanup()

    PddlEnv.close = close


class Episode:
    def __init__(self, benchmark, data_root, index_root, mode, max_steps, task):
        self.benchmark = benchmark
        self.task = task
        if benchmark == "alfworld":
            from recipe.alfworld.env.alfworld_wrapper import AlfworldTextworldEnv

            install_alfworld_cleanup()
            path = Path(task["game_relative_path"])
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Expected a relative ALFWorld game path")
            self.env = AlfworldTextworldEnv(data_root, max_episode_steps=max_steps)
            self.actions_key = "admissible_commands"
            self.goal = task["goal_text"]
        elif benchmark == "webshop":
            self.env = webshop_engine(data_root, index_root, mode)
            self.actions_key = "available_actions"
            self.goal_index = int(task["goal_index"])
        else:
            raise ValueError(f"Unknown task domain: {benchmark}")

    def reset(self):
        if self.benchmark == "alfworld":
            self.observation, self.info = self.env.reset_with_info(
                self.task["game_relative_path"]
            )
        else:
            self.observation, self.state, self.info = self.env.reset(self.goal_index)
            self.goal = self.info["instruction"]

    def step(self, action):
        if self.benchmark == "alfworld":
            if action not in (self.info.get(self.actions_key) or ()):
                return 0.0, False, False, False
            self.observation, _, done, self.info = self.env.step(action)
            success = bool(self.info["success"])
            return float(success), done or success, success, True

        if not (
            action.startswith("search[") and action.endswith("]")
        ) and action not in (self.info.get(self.actions_key) or ()):
            return 0.0, False, False, False
        result = self.env.step(self.goal_index, self.state, action)
        self.observation, self.state, self.info = (
            result.observation,
            result.env_state,
            result.info,
        )
        return (
            float(result.reward),
            result.done,
            bool(result.info.get("success")),
            not bool(result.info.get("error")),
        )

    def prompt(self, *, include_goal=True):
        actions = "\n".join(self.info.get(self.actions_key) or ())
        goal = f"Goal: {self.goal}\n\n" if include_goal else ""
        return (
            f"{goal}Observation:\n{self.observation}\n\nAvailable actions:\n{actions}"
        )

    def close(self):
        if self.benchmark == "alfworld":
            self.env._close_env()
