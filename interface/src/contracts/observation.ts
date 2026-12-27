/** Transport representation of an immutable raw observation. */
export interface ObservationDTO {
  readonly observation_id: string;
  readonly input_value: unknown;
  readonly output_value: unknown;
  readonly metadata: Readonly<Record<string, unknown>>;
}

/** Explicit metadata for a numerical coordinate system. */
export interface RepresentationSpecDTO {
  readonly representation_id: string;
  readonly version: string;
  readonly dimension: number;
  readonly coordinate_system: string;
  readonly provenance: string;
  readonly transform_description: string;
}
