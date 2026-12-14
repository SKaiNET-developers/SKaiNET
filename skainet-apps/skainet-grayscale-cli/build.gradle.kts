plugins {
    alias(libs.plugins.jetbrainsKotlinJvm)
    application
}

dependencies {
    implementation(project(":skainet-lang:skainet-lang-core"))
    implementation(project(":skainet-backends:skainet-backend-cpu"))
    testImplementation(kotlin("test"))
}

application {
    mainClass.set("sk.ainet.apps.grayscale.GrayscaleImageCliKt")
}
