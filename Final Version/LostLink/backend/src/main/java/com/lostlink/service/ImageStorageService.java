package com.lostlink.service;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.Locale;
import java.util.UUID;

@Service
public class ImageStorageService {
    private final Path root;

    public ImageStorageService(@Value("${lostlink.storage-root}") String storageRoot) {
        this.root = Paths.get(storageRoot).toAbsolutePath().normalize();
        try {
            Files.createDirectories(this.root);
        } catch (IOException e) {
            throw new IllegalStateException("Cannot create private upload directory", e);
        }
    }

    public String save(MultipartFile file) throws IOException {
        String type = file.getContentType() == null ? "" : file.getContentType().toLowerCase(Locale.ROOT);
        String ext = switch (type) {
            case "image/jpeg" -> ".jpg";
            case "image/png" -> ".png";
            case "image/webp" -> ".webp";
            default -> throw new IllegalArgumentException("Only JPG, PNG and WebP images are accepted.");
        };

        if (file.getSize() <= 0 || file.getSize() > 8L * 1024 * 1024) {
            throw new IllegalArgumentException("Each photo must be between 1 byte and 8 MB.");
        }

        byte[] bytes = file.getBytes();
        boolean jpeg = bytes.length >= 3 && (bytes[0] & 0xff) == 0xff
                && (bytes[1] & 0xff) == 0xd8 && (bytes[2] & 0xff) == 0xff;
        byte[] pngSignature = new byte[] {(byte)0x89,0x50,0x4e,0x47,0x0d,0x0a,0x1a,0x0a};
        boolean png = bytes.length >= 8 && Arrays.equals(Arrays.copyOf(bytes, 8), pngSignature);
        boolean webp = bytes.length >= 12
                && new String(bytes, 0, 4, java.nio.charset.StandardCharsets.US_ASCII).equals("RIFF")
                && new String(bytes, 8, 4, java.nio.charset.StandardCharsets.US_ASCII).equals("WEBP");

        if (!(".jpg".equals(ext) && jpeg || ".png".equals(ext) && png || ".webp".equals(ext) && webp)) {
            throw new IllegalArgumentException("The uploaded file content does not match its image type.");
        }

        return savePngOrOriginal(bytes, ext);
    }

    public String saveForegroundPng(byte[] bytes) throws IOException {
        byte[] pngSignature = new byte[] {(byte)0x89,0x50,0x4e,0x47,0x0d,0x0a,0x1a,0x0a};
        if (bytes == null || bytes.length < 8 || bytes.length > 40L * 1024 * 1024
                || !Arrays.equals(Arrays.copyOf(bytes, 8), pngSignature)) {
            throw new IllegalArgumentException("Invalid foreground PNG data.");
        }
        return savePngOrOriginal(bytes, ".png");
    }

    private String savePngOrOriginal(byte[] bytes, String extension) throws IOException {
        String key = UUID.randomUUID() + extension;
        Path target = root.resolve(key).normalize();
        if (!target.startsWith(root)) {
            throw new IllegalArgumentException("Invalid storage path.");
        }
        Files.write(target, bytes);
        return key;
    }

    public void delete(String key) throws IOException {
        Path target = root.resolve(key).normalize();
        if (!target.startsWith(root)) {
            throw new IllegalArgumentException("Invalid storage path.");
        }
        Files.deleteIfExists(target);
    }
    public Path resolve(String key) {
        Path target = root.resolve(key).normalize();
        if (!target.startsWith(root) || !Files.exists(target)) {
            throw new IllegalArgumentException("Photo not found.");
        }
        return target;
    }
}
