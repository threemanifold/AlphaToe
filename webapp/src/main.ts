import "./ui/style.css";
import { App, GameName } from "./ui/app";
import { MLP } from "./net/mlp";

const base = import.meta.env.BASE_URL.replace(/\/?$/, "/");
const cache = new Map<GameName, Promise<MLP>>();
const loadModel = (game: GameName) => {
  if (!cache.has(game)) cache.set(game, MLP.load(`${base}models/${game}.json`));
  return cache.get(game)!;
};

const app = new App(document.getElementById("app")!, loadModel);
void app.start();
(window as unknown as { alphatoe: App }).alphatoe = app;   // handy for poking around in the console
