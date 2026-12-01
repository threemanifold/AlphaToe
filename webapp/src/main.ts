import "./ui/style.css";
import { App, GameName } from "./ui/app";
import { loadModel as fetchModel } from "./net/load";
import { PolicyValueModel } from "./net/model";

const base = import.meta.env.BASE_URL.replace(/\/?$/, "/");
const cache = new Map<GameName, Promise<PolicyValueModel>>();
const loadModel = (game: GameName) => {
  if (!cache.has(game)) cache.set(game, fetchModel(`${base}models/${game}.json`));
  return cache.get(game)!;
};

const app = new App(document.getElementById("app")!, loadModel);
void app.start();
(window as unknown as { alphatoe: App }).alphatoe = app;   // handy for poking around in the console
