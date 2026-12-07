package com.lostlink.service;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Service;
import org.springframework.util.LinkedMultiValueMap;
import org.springframework.util.MultiValueMap;
import org.springframework.web.client.RestClient;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

@Service
public class ImageSimilarityClientService {
    private final RestClient client;
    private final String url;
    private final String token;

    public ImageSimilarityClientService(
            RestClient client,
            @Value("${lostlink.ml-url}") String url,
            @Value("${lostlink.ml-token}") String token) {
        this.client = client;
        this.url = url;
        this.token = token;
    }

    @SuppressWarnings("unchecked")
    public Map<String, Object> compareBatch(List<byte[]> images) {
        if (images == null || images.size() < 2 || images.size() > 50) {
            throw new IllegalArgumentException("Image batch must contain between 2 and 50 images.");
        }

        MultiValueMap<String, Object> body = new LinkedMultiValueMap<>();

        for (int i = 0; i < images.size(); i++) {
            byte[] data = images.get(i);
            if (data == null || data.length == 0) {
                throw new IllegalArgumentException("An image is empty.");
            }

            final int index = i;
            ByteArrayResource resource = new ByteArrayResource(data) {
                @Override
                public String getFilename() {
                    return "image-" + index + ".jpg";
                }
            };

            HttpHeaders partHeaders = new HttpHeaders();
            partHeaders.setContentType(MediaType.APPLICATION_OCTET_STREAM);

            body.add("images", new HttpEntity<>(resource, partHeaders));
        }

        Map<String, Object> response = client.post()
                .uri(url + "/api/v1/image/batch-diagnostic")
                .header("X-ML-Token", token)
                .contentType(MediaType.MULTIPART_FORM_DATA)
                .body(body)
                .retrieve()
                .body(Map.class);

        if (response == null || !"ok".equals(response.get("status"))
                || !(response.get("pairs") instanceof List<?>)) {
            throw new IllegalStateException("Invalid image similarity response.");
        }

        return response;
    }

    public Map<String, Object> unavailableResult() {
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("status", "unavailable");
        result.put("diagnosticOnly", true);
        result.put("miraNetChanged", false);
        return result;
    }
}
