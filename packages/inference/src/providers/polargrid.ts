/**
 * See the registered mapping of HF model ID => PolarGrid model ID here:
 *
 * https://huggingface.co/api/partners/polargrid/models
 *
 * This is a publicly available mapping.
 *
 * If you want to try to run inference for a new model locally before it's registered on huggingface.co,
 * you can add it to the dictionary "HARDCODED_MODEL_ID_MAPPING" in consts.ts, for dev purposes.
 *
 * - If you work at PolarGrid and want to update this mapping, please use the model mapping API we provide on huggingface.co
 * - If you're a community member and want to add a new supported HF model to PolarGrid, please open an issue on the present repo
 * and we will tag PolarGrid team members.
 *
 * Thanks!
 */
import { BodyParams, UrlParams, RequestArgs } from "../types.js";
import { TaskProviderHelper, BaseConversationalTask, type AutomaticSpeechRecognitionTaskHelper } from "./providerHelper.js";
import type { AutomaticSpeechRecognitionArgs } from "../tasks/audio/automaticSpeechRecognition.js";
import type { AutomaticSpeechRecognitionOutput } from "@huggingface/tasks";
import { InferenceClientProviderOutputError } from "../errors.js";

const POLARGRID_API_BASE_URL = "https://api.polargrid.ai";

export class PolarGridConversational extends BaseConversationalTask {
  constructor() {
    super("polargrid", POLARGRID_API_BASE_URL);
  }

  override makeRoute(): string {
    return "/v1/chat/completions";
  }

  // Override if needed for custom payload handling
  override preparePayload(params: BodyParams): Record<string, unknown> {
    return super.preparePayload(params);
  }
}

export class PolarGridASR extends TaskProviderHelper implements AutomaticSpeechRecognitionTaskHelper {
  constructor() {
    super("polargrid", POLARGRID_API_BASE_URL);
  }

  override makeRoute(params: UrlParams): string {
    return "/automatic-speech-recognition";
  }

  override preparePayload(params: BodyParams): Record<string, unknown> {
    return {
      inputs: params.args.inputs,
      parameters: params.args.parameters || {}
    };
  }

  async preparePayloadAsync(args: AutomaticSpeechRecognitionArgs): Promise<RequestArgs> {
    return "data" in args
      ? args
      : {
          ...args,
          data: args.inputs,
        };
  }

  override async getResponse(response: unknown): Promise<AutomaticSpeechRecognitionOutput> {
    const res = response as { text: string; chunks?: Array<{text: string; timestamp: number[]}> };
    if (typeof res?.text !== "string") {
      throw new InferenceClientProviderOutputError(
        `Received malformed response from PolarGrid ASR API: expected { text: string } format, got instead: ${JSON.stringify(
          response,
        )}`,
      );
    }
    return { text: res.text };
  }
}
