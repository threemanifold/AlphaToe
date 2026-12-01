import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { modelFromBuffers } from "../src/net/load";
import { Manifest, PolicyValueModel } from "../src/net/model";
import { Othello } from "../src/games/othello";
import { TicTacToe } from "../src/games/tictactoe";
import { UltimateTicTacToe } from "../src/games/ultimate";
import { Game, GameState } from "../src/games/types";

export interface FixturePosition {
  moves: number[]; player: number; terminal: boolean; outcome: number | null; legal: number[]; obs: number[];
  priors?: number[]; value?: number;
}
export interface Fixture { game: string; positions: FixturePosition[]; searches: { moves: number[]; sims: number; visits: number[]; value: number }[] }

export function loadFixture(game: string): Fixture {
  return JSON.parse(readFileSync(resolve(__dirname, `fixtures/${game}.json`), "utf8"));
}

export function loadModel(game: string): PolicyValueModel {
  const manifest: Manifest = JSON.parse(readFileSync(resolve(__dirname, `../public/models/${game}.json`), "utf8"));
  const buf = readFileSync(resolve(__dirname, `../public/models/${game}.bin`));
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  return modelFromBuffers(manifest, ab);
}

export function makeGame(name: string): Game<GameState> {
  const game = name === "ultimate" ? new UltimateTicTacToe() : name === "othello6" ? new Othello(6) : new TicTacToe();
  return game as unknown as Game<GameState>;
}

export function replay(game: Game<GameState>, moves: number[]): GameState {
  let s = game.initial();
  for (const a of moves) s = game.next(s, a);
  return s;
}
