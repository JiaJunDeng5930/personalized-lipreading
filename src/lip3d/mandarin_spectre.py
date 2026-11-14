"""Recognize Mandarin using speech-aware SPECTRE reconstruction and a 3D prior."""
from .mandarin_mesh import predict_reconstructed_video
from .spectre import SpectreEncoder, FaceCropper, export_motion, extraction_provenance


def predict_video(video, checkpoint, spectre_checkpoint, landmarks, thunder_source,
                  backbone, geometry, output, sample_id='query', beam=64, top_n=8,
                  window_seconds=None):
    def reconstruct(source, destination):
        # Sequential frozen stages keep reconstruction weights out of the mesh
        # encoder's peak memory footprint.
        encoder = SpectreEncoder(spectre_checkpoint, device='cpu', precision='float32')
        cropper = FaceCropper(landmarks)
        provenance = extraction_provenance(spectre_checkpoint, landmarks, 'float32')
        report = export_motion(encoder, cropper, source, destination, provenance)
        return dict(report, recorded_seconds=report['duration_seconds'])

    return predict_reconstructed_video(video, checkpoint, reconstruct, thunder_source,
        backbone, geometry, output, sample_id, beam, top_n, window_seconds)
