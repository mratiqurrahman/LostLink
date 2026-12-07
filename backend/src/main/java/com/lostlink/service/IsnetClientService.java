package com.lostlink.service;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Service;
import org.springframework.util.LinkedMultiValueMap;
import org.springframework.util.MultiValueMap;
import org.springframework.web.client.RestClient;
import org.springframework.web.server.ResponseStatusException;
import org.springframework.http.HttpStatus;

@Service
public class IsnetClientService {
    private final RestClient client;
    private final String url;
    private final String token;

    public IsnetClientService(
            RestClient client,
            @Value("${lostlink.ml-url}") String url,
            @Value("${lostlink.ml-token}") String token) {
        this.client = client;
        this.url = url;
        this.token = token;
    }

    public byte[] createForeground(byte[] originalBytes) {
        try {
            ByteArrayResource image = new ByteArrayResource(originalBytes) {
                @Override
                public String getFilename() {
                    return "original-image";
                }
            };

            MultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
            body.add("image", image);

            byte[] result = client.post()
                    .uri(url + "/api/v1/image/foreground")
                    .header("X-ML-Token", token)
                    .contentType(MediaType.MULTIPART_FORM_DATA)
                    .body(body)
                    .retrieve()
                    .body(byte[].class);

            byte[] pngSignature = new byte[] {
                    (byte) 0x89, 0x50, 0x4e, 0x47,
                    0x0d, 0x0a, 0x1a, 0x0a
            };

            if (result == null || result.length < pngSignature.length
                    || !java.util.Arrays.equals(
                            java.util.Arrays.copyOf(result, pngSignature.length),
                            pngSignature)) {
                throw new IllegalStateException("ISNet returned an invalid PNG image.");
            }

            return result;
        } catch (Exception e) {
            throw new ResponseStatusException(
                    HttpStatus.SERVICE_UNAVAILABLE,
                    "Background removal is temporarily unavailable.");
        }
    }
}
